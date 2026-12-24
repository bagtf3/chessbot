"""Pieces the models are assembled from: the xc0-bpa stem, conv and transformer
blocks, and the packing of from / to scores into the 1858 policy logits."""
import random

import pyfastchess
import torch
import torch.nn as nn
import torch.nn.functional as F

SEQ_LEN = 64
# history frames in an xc0-bpa row, as pyfastchess writes them
HISTORY_K = 6
ATTACK_WIDTH = 12 * 64   # pyfastchess attack_counts: us P..K, them P..K per square
ATK_SCALE_INIT = 0.25
PRELU_INIT, PRELU_MIN, PRELU_MAX = 0.03, -0.5, 0.5
CONV_GROUPS = 4
DROPOUT = 0.05
SMOL_CH, SMOL_H, SMOL_GEN = 32, 256, 256


class ChessModel(nn.Module):
    """Training hooks every model shares. Subclasses keep their transformer
    blocks in `blocks`."""

    def set_dropout(self, duty):
        """Each block's dropout sites run with chance `duty`, flipped
        independently; off = eval mode, no kernel launched."""
        for blk in self.blocks:
            blk.attn_drop.train(random.random() < duty)
            blk.ff_drop.train(random.random() < duty)

    def project_params(self):
        """Clamp PReLU slopes back into range; call after each optimizer step."""
        if not hasattr(self, "prelu_list"):
            self.prelu_list = [m for m in self.modules() if isinstance(m, nn.PReLU)]
        with torch.no_grad():
            for m in self.prelu_list:
                m.weight.clamp_(PRELU_MIN, PRELU_MAX)


def unpack_bits(x, bit_scale):
    """All 8 bits of x (float tensor of integers in [0, 255]) as 0/1 on a new
    last dim, bit 0 first; bit_scale is the [8] buffer of 2**-i. Floor only, so
    it exports to TRT without bitwise ops, and is exact in fp16."""
    y = x.unsqueeze(-1) * bit_scale
    return torch.floor(y) - 2 * torch.floor(y * 0.5)


def attach_spatial_planes(m):
    """4 spatial planes (ones, checkerboard, rank, file), each with a free
    learnable scale; appended after the stem norm so it can't destroy them."""
    m.xc0h_ones_scale    = nn.Parameter(torch.tensor(1.0))
    m.xc0h_checker_scale = nn.Parameter(torch.tensor(1.0))
    m.xc0h_rank_scale    = nn.Parameter(torch.tensor(1.0))
    m.xc0h_file_scale    = nn.Parameter(torch.tensor(1.0))
    sqs = torch.arange(64).float()
    ranks, files = sqs // 8, sqs % 8
    m.register_buffer("xc0h_spatial", torch.stack([
        torch.ones(64),
        ((ranks + files) % 2) * 2 - 1,
        ranks / 7.0 * 2 - 1,
        files / 7.0 * 2 - 1,
    ], dim=-1).unsqueeze(0))                                        # [1, 64, 4]


def add_spatial_planes(m, x, width):
    """[B, 64, width - 4] -> spatial planes appended -> [B, width, 8, 8]."""
    B = x.shape[0]
    scales = torch.stack([m.xc0h_ones_scale, m.xc0h_checker_scale,
                          m.xc0h_rank_scale, m.xc0h_file_scale])
    spatial = m.xc0h_spatial.to(x.dtype).expand(B, -1, -1) * scales
    x = torch.cat([x, spatial], dim=-1)
    return x.reshape(B, 8, 8, width).permute(0, 3, 1, 2).contiguous()


def attach_stem(m, width):
    """Attach the xc0-bpa stem (uint8 rows, layout in pyfastchess backend.hpp).
    Per square: K*12 piece bits, 12 attack counts, an ep flag, and the broadcast
    rep / stm / hmc / castling / frame-present values. Pair with stem_forward."""
    K = HISTORY_K
    in_ch = K * 12 + 12 + 1 + K + 1 + 1 + 4 + (K - 1)
    m.xc0bpa_proj    = nn.Linear(in_ch, width - 4)
    m.xc0bpa_proj_ln = nn.LayerNorm(width - 4)
    m.atk_scale      = nn.Parameter(torch.tensor(ATK_SCALE_INIT))
    m.register_buffer("xc0bpa_sq", torch.arange(64).float().unsqueeze(0), persistent=False)
    m.register_buffer(
        "bit_scale", torch.tensor([2.0 ** -i for i in range(8)]), persistent=False)
    attach_spatial_planes(m)


def stem_forward(m, x_in, width):
    """Run the stem attached by attach_stem. Returns [B, width, 8, 8]."""
    B = x_in.shape[0]
    dtype = m.xc0bpa_proj.weight.dtype
    x = x_in.to(dtype)                       # uint8 -> float is the cast TRT takes
    K = HISTORY_K
    P = K * 96
    bs = m.bit_scale
    planes = unpack_bits(x[:, :P].view(B, K * 12, 8), bs)               # [B, K*12, r, f]
    planes = planes.view(B, K * 12, 64).transpose(1, 2)                 # [B, 64, K*12]
    atk = x[:, P:P + ATTACK_WIDTH].view(B, 12, 64).transpose(1, 2) * m.atk_scale
    meta = x[:, P + ATTACK_WIDTH:]
    ep = (meta[:, 1:2] == m.xc0bpa_sq.to(dtype)).to(dtype).unsqueeze(-1)  # [B, 64, 1]
    glob = torch.cat([
        unpack_bits(meta[:, 2], bs)[:, :K + 1],                         # rep x K, stm
        meta[:, 0:1] / 99.0 * 2.0 - 1.0,                                # hmc
        unpack_bits(meta[:, 3], bs)[:, :4],                             # castling
        unpack_bits(meta[:, 4], bs)[:, :K - 1],                         # frames present
    ], dim=-1).unsqueeze(1).expand(B, 64, -1)
    fused = torch.cat([planes, atk, ep, glob], dim=-1)                  # [B, 64, in_ch]
    return add_spatial_planes(m, m.xc0bpa_proj_ln(m.xc0bpa_proj(fused)), width)


def channel_norm(norm, x):
    """LayerNorm over the channels of an NCHW tensor."""
    return norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvBlock(nn.Module):
    """Plain residual pair of 3x3 convs."""

    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.c1 = nn.Conv2d(d, d, 3, padding=1)
        self.c2 = nn.Conv2d(d, d, 3, padding=1, bias=False)
        self.a1 = nn.PReLU(d, init=PRELU_INIT)
        self.a2 = nn.PReLU(d, init=PRELU_INIT)

    def forward(self, x):
        h = self.a1(self.c1(channel_norm(self.norm, x)))
        return x + self.a2(self.c2(h))


class GatedConvBlock(nn.Module):
    """Two grouped convs that widen to 2d, each followed by a pointwise. The
    first half's output gates the second."""

    def __init__(self, d):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.c1 = nn.Conv2d(d, 2 * d, 3, padding=1, groups=CONV_GROUPS)
        self.p1 = nn.Conv2d(2 * d, d, 1, bias=False)
        self.c_gate = nn.Conv2d(d, d, 1)
        self.c2 = nn.Conv2d(d, 2 * d, 3, padding=1, groups=CONV_GROUPS)
        self.p2 = nn.Conv2d(2 * d, d, 1, bias=False)
        self.a1 = nn.PReLU(2 * d, init=PRELU_INIT)
        self.a2 = nn.PReLU(2 * d, init=PRELU_INIT)

    def forward(self, x):
        h = self.p1(self.a1(self.c1(channel_norm(self.n1, x))))
        gate = torch.sigmoid(self.c_gate(h))
        return x + gate * self.p2(self.a2(self.c2(h)))


class SplitGateConvBlock(nn.Module):
    """GatedConvBlock whose last pointwise writes 2d channels, split into a
    linear update half and a sigmoid gate half."""

    def __init__(self, d):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.c1 = nn.Conv2d(d, 2 * d, 3, padding=1, groups=CONV_GROUPS)
        self.p1 = nn.Conv2d(2 * d, d, 1, bias=False)
        self.c2 = nn.Conv2d(d, 2 * d, 3, padding=1, groups=CONV_GROUPS)
        self.p2 = nn.Conv2d(2 * d, 2 * d, 1)
        self.a1 = nn.PReLU(2 * d, init=PRELU_INIT)
        self.a2 = nn.PReLU(2 * d, init=PRELU_INIT)

    def forward(self, x):
        h = self.p1(self.a1(self.c1(channel_norm(self.n1, x))))
        u, g = self.p2(self.a2(self.c2(h))).chunk(2, dim=1)
        return x + u * torch.sigmoid(g)


class Attention(nn.Module):
    """Self-attention with an optional gate read from the query: "sigmoid"
    scales the output by sigmoid(g(x)), "tanh" by 1 + tanh(g(x)), starting at 1."""

    def __init__(self, d, heads, gate=None):
        super().__init__()
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d, bias=False)   # softmax is shift-invariant per query
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.g = nn.Linear(d, d) if gate else None
        if gate == "tanh":
            nn.init.zeros_(self.g.weight)
            nn.init.zeros_(self.g.bias)
        self.gate = gate
        self.heads = heads
        self.head_dim = d // heads

    def forward(self, x, bias=None):
        B, T, d = x.shape
        q = self.q(x).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        mask = None if bias is None else bias.to(q.dtype)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        a = a.transpose(1, 2).reshape(B, T, d)
        if self.gate == "sigmoid":
            a = a * torch.sigmoid(self.g(x))
        elif self.gate == "tanh":
            a = a * (1 + torch.tanh(self.g(x)))
        return self.o(a)


class Smolgen(nn.Module):
    """A block's half of lc0's smolgen: the 64 squares -> one vector per head,
    which `shared` (one Linear for the whole model) maps to a 64x64 attention bias."""

    def __init__(self, d, heads):
        super().__init__()
        self.compress = nn.Linear(d, SMOL_CH, bias=False)
        self.hidden = nn.Linear(SMOL_CH * SEQ_LEN, SMOL_H)
        self.hidden_norm = nn.LayerNorm(SMOL_H)
        self.gen = nn.Linear(SMOL_H, heads * SMOL_GEN)
        self.gen_norm = nn.LayerNorm(heads * SMOL_GEN)
        self.heads = heads

    def forward(self, x, shared):
        B = x.shape[0]
        h = self.hidden_norm(F.silu(self.hidden(self.compress(x).flatten(1))))
        g = self.gen_norm(F.silu(self.gen(h))).view(B, self.heads, SMOL_GEN)
        return shared(g).view(B, self.heads, SEQ_LEN, SEQ_LEN)


class TxBlock(nn.Module):
    """Pre-norm transformer block with a SwiGLU or a plain gelu feed-forward."""

    def __init__(self, d, heads, ff, swiglu=True, gate=None, smolgen=False):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = Attention(d, heads, gate)
        self.n2 = nn.LayerNorm(d)
        self.swiglu = swiglu
        if swiglu:
            self.gate = nn.Linear(d, ff)
            self.up = nn.Linear(d, ff)
            self.down = nn.Linear(ff, d, bias=False)
        else:
            self.ff1 = nn.Linear(d, ff)
            self.ff2 = nn.Linear(ff, d, bias=False)
        self.smol = Smolgen(d, heads) if smolgen else None
        self.attn_drop = nn.Dropout(DROPOUT)
        self.ff_drop = nn.Dropout(DROPOUT)

    def forward(self, x, smol_gen=None):
        n = self.n1(x)
        bias = None if self.smol is None else self.smol(n, smol_gen)
        x = x + self.attn_drop(self.attn(n, bias))
        n = self.n2(x)
        if self.swiglu:
            h = self.down(F.silu(self.gate(n)) * self.up(n))
        else:
            h = self.ff2(F.gelu(self.ff1(n)))
        return x + self.ff_drop(h)


def attach_policy_index(m):
    """Attach the indices that pick the 1858 sometimes-legal moves out of the
    from x to grid and the promotion grid. Pair with pack_policy."""
    sl_idx = torch.from_numpy(
        pyfastchess.build_sometimes_legal_mask()).bool().nonzero(as_tuple=True)[0]
    # promo grid is type*64 + to_file*8 + from_file; gather it in pyfastchess's
    # packed tail order: valid file pairs (from outer, to inner) x type (q, r, b)
    promo_idx = torch.tensor([
        t * 64 + tf * 8 + ff
        for ff in range(8) for tf in range(max(0, ff - 1), min(7, ff + 1) + 1)
        for t in range(3)])
    m.n_main = int((sl_idx < SEQ_LEN * SEQ_LEN).sum())
    m.register_buffer("sl_idx", sl_idx)
    m.register_buffer("promo_idx", promo_idx, persistent=False)


def pack_policy(m, B, scores, promo_from, promo_to):
    """from x to scores [B, 64, 64] and per-file promotion terms [B, 8, 3] for
    the rank 7 from-squares and rank 8 to-squares -> [B, 1858] logits."""
    main = scores.reshape(B, 64 * 64)
    last_rank = scores[:, 48:56, 56:64]
    promo = (last_rank[..., None] + promo_from[:, :, None, :] + promo_to[:, None, :, :]
             ).permute(0, 3, 2, 1).reshape(B, 192)
    return torch.cat([main[:, m.sl_idx[:m.n_main]], promo[:, m.promo_idx]], dim=-1)
