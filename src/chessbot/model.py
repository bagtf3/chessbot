"""PyTorch models for Xerces. VARIANTS holds each model's cfg, PT_BUILDERS maps
the same names to fn(cfg) -> nn.Module."""
from __future__ import annotations

SEQ_LEN    = 64
# history frames in an xc0-bpa row, as pyfastchess writes them
HISTORY_K  = 6

VARIANTS: dict[str, dict] = {
    "m137s_8c8t_d256_smolgen": dict(
        conv_filters=256, wide_filters=512, num_heads=8, ff_dim=1024,
        n_plain=2, n_gated=6, n_ff=0, n_swiglu=8, n_wide=0, head_proj=True,
        prelu=True,
    ),
    "m137f_8c8t_d256_d512": dict(
        conv_filters=256, wide_filters=512, num_heads=8, ff_dim=1024,
        n_plain=2, n_gated=6, n_ff=4, n_swiglu=2, n_wide=2, prelu=True,
    ),
    "m137f_8c8t_4d256_4d512": dict(
        conv_filters=256, wide_filters=512, num_heads=8, ff_dim=1024,
        n_plain=2, n_gated=6, n_ff=3, n_swiglu=1, n_wide=4, prelu=True,
    ),
    "m137f_8c8t_5d256_3d512": dict(
        conv_filters=256, wide_filters=512, num_heads=8, ff_dim=1024,
        n_plain=2, n_gated=6, n_ff=4, n_swiglu=1, n_wide=3, prelu=True,
    ),
    "m137f_4c8t_4d256_4d512": dict(
        conv_filters=256, wide_filters=512, num_heads=8, ff_dim=1024,
        n_plain=2, n_gated=2, n_ff=4, n_swiglu=0, n_wide=4, prelu=True,
    ),
    "m137f_4g_6d256_4d512": dict(
        conv_filters=256, wide_filters=512, num_heads=8, ff_dim=1024,
        n_plain=0, n_gated=4, end_split=True, n_ff=6, n_swiglu=0, n_wide=4,
        prelu=True,
    ),
    "m137f_2g_4d256_4d512s": dict(
        conv_filters=256, wide_filters=512, num_heads=8, ff_dim=1024,
        n_plain=0, n_gated=2, end_split=True, n_ff=4, n_swiglu=0, n_wide=4,
        wide_smolgen=True, prelu=True,
    ),
    "m137f_2g_6d256_4d512s": dict(
        conv_filters=256, wide_filters=512, num_heads=8, ff_dim=1024,
        n_plain=0, n_gated=2, end_split=True, n_ff=6, n_swiglu=0, n_wide=4,
        wide_smolgen=True, prelu=True,
    ),
    "m137f_4g_8d256_2d512s": dict(
        conv_filters=256, wide_filters=512, num_heads=8, ff_dim=1024,
        n_plain=0, n_gated=4, end_split=True, n_ff=6, n_swiglu=2, n_wide=2,
        wide_smolgen=True, prelu=True,
    ),
    "m137f_4g8t_4d256_4d512": dict(
        conv_filters=256, wide_filters=512, num_heads=8, ff_dim=1024,
        n_plain=0, n_gated=4, end_split=True, n_ff=4, n_swiglu=0, n_wide=4,
        prelu=True,
    ),
    "m137f_4g_4d256_4d512s": dict(
        conv_filters=256, wide_filters=512, num_heads=8, ff_dim=1024,
        n_plain=0, n_gated=4, end_split=True, n_ff=4, n_swiglu=0, n_wide=4,
        wide_smolgen=True, prelu=True,
    ),
    "m12t_10d256_2d512s": dict(
        conv_filters=256, wide_filters=512, num_heads=8, ff_dim=1024,
        n_plain=0, n_gated=0, n_ff=6, n_swiglu=4, n_wide=2,
        wide_smolgen=True, prelu=True,
    ),
    "m137_4g10t_d256s": dict(
        conv_filters=256, wide_filters=512, num_heads=8, ff_dim=1024,
        n_plain=0, n_gated=4, end_split=True, n_ff=0, n_swiglu=10, n_wide=0,
        head_proj=True, prelu=True,
    ),
    "m137s_2g4t_d64": dict(
        conv_filters=64, wide_filters=128, num_heads=4, ff_dim=256,
        n_plain=0, n_gated=2, end_split=True, n_ff=0, n_swiglu=4, n_wide=0,
        head_proj=True, prelu=True,
    ),
    "m137f_2g_2d256_6d512s": dict(
        conv_filters=256, wide_filters=512, num_heads=8, ff_dim=1024,
        n_plain=0, n_gated=2, end_split=True, n_ff=2, n_swiglu=0, n_wide=6,
        wide_smolgen=True, prelu=True,
    ),
    "m137f_2g_8d512s": dict(
        conv_filters=256, wide_filters=512, num_heads=8, ff_dim=1024,
        n_plain=0, n_gated=2, end_split=True, n_ff=0, n_swiglu=0, n_wide=8,
        wide_smolgen=True, prelu=True,
    ),
}


# ---------------------------------------------------------------------------
# PyTorch shared helpers
# ---------------------------------------------------------------------------


def make_rms1d(d: int, eps: float = 1e-6):
    """RMSNorm over the last dim. Param is named `scale` to stay key-compatible
    with the inline RMSNorm the smartgate heads have always used."""
    import torch
    import torch.nn as nn

    class Rms1d(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.ones(d))

        def forward(self, x):
            x = x.clamp(-250.0, 250.0)
            xf = x.float()
            y = xf / xf.pow(2).mean(-1, keepdim=True).add(eps).sqrt()
            return (y * self.scale.float()).to(x.dtype)

    return Rms1d()


def make_l1norm(d: int, eps: float = 1e-6):
    """Mean-abs norm over the last dim, learned per-channel scale and bias. The
    +/-250 clamp caps the residual stream so it cannot grow past fp16 range."""
    import torch
    import torch.nn as nn

    class L1Norm(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.ones(d))
            self.b = nn.Parameter(torch.zeros(d))

        def forward(self, x):
            x = x.clamp(-250.0, 250.0)
            y = x / (x.abs().mean(-1, keepdim=True) + eps)
            return y * self.scale.to(x.dtype) + self.b.to(x.dtype)

    return L1Norm()


def make_l1p5norm(d: int, eps: float = 1e-6):
    """x / mean(|x|^1.5)^(2/3) over the last dim, per-channel scale + bias, in
    the input dtype. The custom Function saves only x and per-token stats."""
    import torch
    import torch.nn as nn

    def stats(x):
        a = x.abs()
        m = (a * (a + eps).sqrt()).mean(-1, keepdim=True) + eps
        with torch.autocast("cuda", enabled=False):
            denom = m.pow(2.0 / 3.0)
        return m, denom

    class L1point5Fn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, scale, b):
            m, denom = stats(x)
            ctx.save_for_backward(x, scale, m, denom)
            return x / denom * scale + b

        @staticmethod
        def backward(ctx, g):
            x, scale, m, denom = ctx.saved_tensors
            y = x / denom
            gs = g * scale
            c = (gs * y).sum(-1, keepdim=True) * (2.0 / (3.0 * x.shape[-1])) / m
            s = (x.abs() + eps).sqrt()
            dx = gs / denom - c * (x.sign() * s + x / (2.0 * s))
            dims = tuple(range(g.dim() - 1))
            return dx, (g * y).sum(dims), g.sum(dims)

    class L1point5Norm(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.ones(d))
            self.b = nn.Parameter(torch.zeros(d))

        def forward(self, x):
            scale, b = self.scale.to(x.dtype), self.b.to(x.dtype)
            if torch.is_grad_enabled() and x.requires_grad:
                return L1point5Fn.apply(x, scale, b)
            return x / stats(x)[1] * scale + b

    return L1point5Norm()


# ---------------------------------------------------------------------------
# PyTorch builders
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# PyTorch builders
# ---------------------------------------------------------------------------


ATTACK_WIDTH = 12 * 64   # pyfastchess attack_counts: us P..K, them P..K per square
ATK_SCALE_INIT = 0.25


def make_stem_norm(norm_type, dim):
    import torch.nn as nn

    norms = {"layernorm": nn.LayerNorm, "rms": make_rms1d, "l1": make_l1norm,
             "l1p5": make_l1p5norm}
    if norm_type not in norms:
        raise ValueError(f"norm_type must be one of {sorted(norms)}, got {norm_type!r}")
    return norms[norm_type](dim)


def unpack_bits(x, bit_scale):
    """All 8 bits of x (float tensor of integers in [0, 255]) as 0/1 on a new
    last dim, bit 0 first; bit_scale is the [8] buffer of 2**-i. Floor only, so
    it exports to TRT without bitwise ops, and is exact in fp16."""
    import torch

    y = x.unsqueeze(-1) * bit_scale
    return torch.floor(y) - 2 * torch.floor(y * 0.5)


def attach_spatial_planes(m):
    """4 spatial planes (ones, checkerboard, rank, file), each with a free
    learnable scale; appended after the stem norm so LN can't destroy them."""
    import torch
    import torch.nn as nn

    m.xc0h_ones_scale    = nn.Parameter(torch.tensor(1.0))
    m.xc0h_checker_scale = nn.Parameter(torch.tensor(1.0))
    m.xc0h_rank_scale    = nn.Parameter(torch.tensor(1.0))
    m.xc0h_file_scale    = nn.Parameter(torch.tensor(1.0))

    sqs = torch.arange(64).float()
    ranks_sq = sqs // 8
    files_sq = sqs % 8
    m.register_buffer("xc0h_spatial", torch.stack([
        torch.ones(64),
        ((ranks_sq + files_sq) % 2) * 2 - 1,
        ranks_sq / 7.0 * 2 - 1,
        files_sq / 7.0 * 2 - 1,
    ], dim=-1).unsqueeze(0))                                        # [1, 64, 4]


def spatial_stem_out(m, projected, CF):
    """[B, 64, CF-4] -> spatial planes appended -> (B, CF, 8, 8)."""
    import torch

    B = projected.shape[0]
    scales  = torch.stack([m.xc0h_ones_scale, m.xc0h_checker_scale,
                           m.xc0h_rank_scale, m.xc0h_file_scale])
    spatial = m.xc0h_spatial.to(projected.dtype).expand(B, -1, -1) * scales  # [B, 64, 4]
    x = torch.cat([projected, spatial], dim=-1)                          # [B, 64, CF]
    return x.reshape(B, 8, 8, CF).permute(0, 3, 1, 2).contiguous()       # [B, CF, 8, 8]


def attach_stem(m, CF, norm_type="layernorm"):
    """Attach the xc0-bpa stem (uint8 input (B, K*96 + 768 + 5), layout in
    pyfastchess backend.hpp). Per square: K*12 piece bits, 12 attack counts,
    an ep flag, and the broadcast rep / stm / hmc / castling / frame-present
    values. Pair with stem_forward."""
    import torch
    import torch.nn as nn

    K = HISTORY_K
    in_ch = K * 12 + 12 + 1 + K + 1 + 1 + 4 + (K - 1)
    m.xc0bpa_proj    = nn.Linear(in_ch, CF - 4)
    m.xc0bpa_proj_ln = make_stem_norm(norm_type, CF - 4)
    m.atk_scale   = nn.Parameter(torch.tensor(ATK_SCALE_INIT))
    m.register_buffer("xc0bpa_sq", torch.arange(64).float().unsqueeze(0), persistent=False)
    m.register_buffer(
        "bit_scale", torch.tensor([2.0 ** -i for i in range(8)]), persistent=False)
    attach_spatial_planes(m)


def stem_forward(m, x_in, CF):
    """Run the stem attached by attach_stem. Returns (B, CF, 8, 8)."""
    import torch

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
    return spatial_stem_out(m, m.xc0bpa_proj_ln(m.xc0bpa_proj(fused)), CF)


def build_pt_m137_franken(cfg: dict, log_params: bool = False):
    """m137f: xc0-bpa input stem -> plain + gated-expandy convs at D
    (end_split selects the GLU-on-output gated block) -> add pos -> 64 tokens
    only: n_ff FF then n_swiglu SwiGLU blocks at D with smolgen, the last of
    those widening to D2 through its feed-forward down (residual added into
    its first D), then n_wide SwiGLU blocks at D2 (smolgen only with
    wide_smolgen). With no D blocks, a linear lift takes the tokens to D2
    after pos. head_proj keeps the whole trunk at D instead: the value head
    reads D and a linear D -> D2 feeds the policy head. Every attention output
    is scaled by sigmoid(g(query)). The trunk has no final norm; each head norms
    its own input. Heads: policy is one residual MLP over the full D2, split
    into from / to halves for a bilinear dot; value is a per-square MLP to 3 WDL
    logits, 1 MCH logit and two sigmoid gates (WDL, MCH), gated, summed over
    squares and scaled by V_SCALE; WDL adds a global bias, MCH takes a tanh with
    no bias (no mate is exactly 0). Returns (policy, wdl, mch). No
    global tokens and no smartgate: the 1858 logits are unmasked, so training
    must mask illegal moves in the loss."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import pyfastchess

    import random

    D        = cfg["conv_filters"]
    D2       = cfg["wide_filters"]
    nh       = cfg.get("num_heads", 8)
    ff_dim   = cfg.get("ff_dim", 1024)
    n_plain  = cfg.get("n_plain", 0)
    n_gated  = cfg.get("n_gated", 0)
    n_ff     = cfg.get("n_ff", 0)
    n_swiglu = cfg.get("n_swiglu", 0)
    n_wide   = cfg.get("n_wide", 0)
    groups   = cfg.get("expandy_groups", 4)
    end_split = cfg.get("end_split", False)
    wide_smolgen = cfg.get("wide_smolgen", False)
    head_proj = cfg.get("head_proj", False)
    dr       = cfg.get("dropout", 0.05)
    prelu    = cfg.get("prelu", False)
    SMOL_CH, SMOL_H, SMOL_GEN = 32, 256, 256
    HD = D2 // 2             # from / to half width
    VH, VH2 = D2 // 2, 64    # value MLP hidden widths
    LEAK = 0.03
    PRELU_MIN, PRELU_MAX = -0.5, 0.5
    POLICY_RANGE_MIN, POLICY_RANGE_MAX = 10.0, 25.0
    POLICY_SCALE_MIN = min(1.0, POLICY_RANGE_MIN / (HD ** 0.5))
    POLICY_SCALE_MAX = max(1.0, POLICY_RANGE_MAX / (HD ** 0.5))
    V_SCALE = SEQ_LEN ** -0.5   # per-square value sums scaled back to one square's spread

    sl_idx = torch.from_numpy(
        pyfastchess.build_sometimes_legal_mask()).bool().nonzero(as_tuple=True)[0]
    n_main = int((sl_idx < 4096).sum())
    # same promo gather as build_pt_expandy_swiglu: pyfastchess's packed tail
    # order, valid file pairs (from outer, to inner) x type (q, r, b)
    promo_idx = torch.tensor([
        t * 64 + tf * 8 + ff
        for ff in range(8) for tf in range(max(0, ff - 1), min(7, ff + 1) + 1)
        for t in range(3)])

    def norm_nchw(norm, x):
        return norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    def make_act(ch):
        return nn.PReLU(ch, init=LEAK) if prelu else nn.LeakyReLU(LEAK)

    class Attention(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.q = nn.Linear(dim, dim)
            self.k = nn.Linear(dim, dim, bias=False)   # softmax is shift-invariant per query
            self.v = nn.Linear(dim, dim)
            self.o = nn.Linear(dim, dim)
            self.g = nn.Linear(dim, dim)
            self.head_dim = dim // nh

        def forward(self, x, bias=None):
            B, T, dim = x.shape
            q = self.q(x).view(B, T, nh, self.head_dim).transpose(1, 2)
            k = self.k(x).view(B, T, nh, self.head_dim).transpose(1, 2)
            v = self.v(x).view(B, T, nh, self.head_dim).transpose(1, 2)
            mask = None if bias is None else bias.to(q.dtype)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            a = a.transpose(1, 2).reshape(B, T, dim)
            return self.o(a * torch.sigmoid(self.g(x)))

    class Smolgen(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.compress = nn.Linear(d, SMOL_CH, bias=False)
            self.hidden = nn.Linear(SMOL_CH * SEQ_LEN, SMOL_H)
            self.hidden_norm = nn.LayerNorm(SMOL_H)
            self.gen = nn.Linear(SMOL_H, nh * SMOL_GEN)
            self.gen_norm = nn.LayerNorm(nh * SMOL_GEN)

        def forward(self, n, shared):
            B = n.shape[0]
            h = self.hidden_norm(F.silu(self.hidden(self.compress(n).flatten(1))))
            g = self.gen_norm(F.silu(self.gen(h))).view(B, nh, SMOL_GEN)
            return shared(g).view(B, nh, SEQ_LEN, SEQ_LEN)

    class ConvBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(D)
            self.c1 = nn.Conv2d(D, D, 3, padding=1)
            self.c2 = nn.Conv2d(D, D, 3, padding=1, bias=False)
            self.a1 = make_act(D)
            self.a2 = make_act(D)

        def forward(self, x):
            h = self.a1(self.c1(norm_nchw(self.norm, x)))
            return x + self.a2(self.c2(h))

    class GatedExpandyConvBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.n1 = nn.LayerNorm(D)
            self.c1 = nn.Conv2d(D, 2 * D, 3, padding=1, groups=groups)
            self.p1 = nn.Conv2d(2 * D, D, 1, bias=False)
            self.c_gate = nn.Conv2d(D, D, 1)
            self.c2 = nn.Conv2d(D, 2 * D, 3, padding=1, groups=groups)
            self.p2 = nn.Conv2d(2 * D, D, 1, bias=False)
            self.a1 = make_act(2 * D)
            self.a2 = make_act(2 * D)

        def forward(self, x):
            h = self.p1(self.a1(self.c1(norm_nchw(self.n1, x))))
            gate = torch.sigmoid(self.c_gate(h))
            return x + gate * self.p2(self.a2(self.c2(h)))

    class EndSplitGatedConvBlock(nn.Module):
        """Gated expandy whose last pointwise writes 2D channels, split into a
        linear update half and a sigmoid gate half (GLU on the block output)."""

        def __init__(self):
            super().__init__()
            self.n1 = nn.LayerNorm(D)
            self.c1 = nn.Conv2d(D, 2 * D, 3, padding=1, groups=groups)
            self.p1 = nn.Conv2d(2 * D, D, 1, bias=False)
            self.c2 = nn.Conv2d(D, 2 * D, 3, padding=1, groups=groups)
            self.p2 = nn.Conv2d(2 * D, 2 * D, 1)
            self.a1 = make_act(2 * D)
            self.a2 = make_act(2 * D)

        def forward(self, x):
            h = self.p1(self.a1(self.c1(norm_nchw(self.n1, x))))
            u, g = self.p2(self.a2(self.c2(h))).chunk(2, dim=1)
            return x + u * torch.sigmoid(g)

    class TxBlock(nn.Module):
        """FF (gelu) or SwiGLU feed-forward; d_out > d widens the residual: the
        feed-forward down writes all d_out and the residual adds into its first d."""

        def __init__(self, d, swiglu, smol, d_out=None):
            super().__init__()
            d_out = d_out or d
            self.n1 = nn.LayerNorm(d)
            self.attn = Attention(d)
            self.n2 = nn.LayerNorm(d)
            self.swiglu = swiglu
            if swiglu:
                self.gate = nn.Linear(d, ff_dim)
                self.up = nn.Linear(d, ff_dim)
                self.down = nn.Linear(ff_dim, d_out, bias=False)
            else:
                self.ff1 = nn.Linear(d, ff_dim)
                self.ff2 = nn.Linear(ff_dim, d_out, bias=False)
            self.smol = Smolgen(d) if smol else None
            self.d = d
            self.widen = d_out > d
            self.attn_drop = nn.Dropout(dr)
            self.ff_drop = nn.Dropout(dr)

        def forward(self, x, smol_gen=None):
            n = self.n1(x)
            bias = self.smol(n, smol_gen) if self.smol is not None else None
            x = x + self.attn_drop(self.attn(n, bias))
            n = self.n2(x)
            if self.swiglu:
                h = self.down(F.silu(self.gate(n)) * self.up(n))
            else:
                h = self.ff2(F.gelu(self.ff1(n)))
            h = self.ff_drop(h)
            if self.widen:
                return torch.cat([x + h[..., :self.d], h[..., self.d:]], dim=-1)
            return x + h

    GatedBlock = EndSplitGatedConvBlock if end_split else GatedExpandyConvBlock

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            attach_stem(self, D)
            self.convs = nn.ModuleList(
                [ConvBlock() for _ in range(n_plain)]
                + [GatedBlock() for _ in range(n_gated)])
            self.pos = nn.Parameter(torch.randn(SEQ_LEN, D) * 0.02)
            self.pos_scale = nn.Parameter(torch.tensor(1.0))

            kinds = [False] * n_ff + [True] * n_swiglu
            widen_at = -1 if head_proj else len(kinds) - 1
            self.lift = nn.Linear(D, D2) if not kinds and not head_proj else None
            self.blocks = nn.ModuleList(
                [TxBlock(D, sw, True, d_out=D2 if i == widen_at else None)
                 for i, sw in enumerate(kinds)]
                + [TxBlock(D2, True, wide_smolgen) for _ in range(n_wide)])
            # one 256 -> 64x64 generator shared by every smolgen block
            self.smol_gen = nn.Linear(SMOL_GEN, SEQ_LEN * SEQ_LEN, bias=False)

            # per square: 3 WDL logits + 1 MCH logit + WDL and MCH gate logits
            # from one shared MLP
            DV = D if head_proj else D2
            self.v_norm = nn.LayerNorm(DV)
            self.v1 = nn.Linear(DV, VH)
            self.v2 = nn.Linear(VH, VH2)
            self.v_out = nn.Linear(VH2, 6)
            self.v_bias = nn.Parameter(torch.zeros(3))
            # True: forward returns the pre-tanh MCH logit (training); export keeps tanh
            self.mch_logit = False

            # one residual MLP over the full width, split into from / to after
            self.p_up = nn.Linear(D, D2) if head_proj else None
            self.p_norm = nn.LayerNorm(D2)
            self.p1 = nn.Linear(D2, D2)
            self.p2 = nn.Linear(D2, D2, bias=False)
            # no gains: unit-scale from / to vectors bound every logit to +-sqrt(HD)
            self.from_dot_norm = nn.LayerNorm(HD, elementwise_affine=False)
            self.to_dot_norm = nn.LayerNorm(HD, elementwise_affine=False)
            self.promo_from = nn.Linear(HD, 3, bias=False)
            self.promo_to = nn.Linear(HD, 3, bias=False)
            # learnable policy logit range multiplier: 1.0 -> +-sqrt(HD) (+-16 for HD=256),
            # clamped in project_params() to [+-10, +-25]
            self.policy_scale = nn.Parameter(torch.tensor(1.0))
            self.register_buffer("sl_idx", sl_idx)
            self.register_buffer("promo_idx", promo_idx, persistent=False)

        def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
            key = prefix + "policy_scale"
            if key not in state_dict:
                state_dict = dict(state_dict)
                state_dict[key] = self.policy_scale.detach().clone()
            super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

        def trunk_forward(self, x_in):
            B = x_in.shape[0]
            x = stem_forward(self, x_in, D)
            for blk in self.convs:
                x = blk(x)
            x = x.permute(0, 2, 3, 1).reshape(B, SEQ_LEN, D)
            x = x + self.pos_scale * self.pos.unsqueeze(0)
            if self.lift is not None:
                x = self.lift(x)
            for blk in self.blocks:
                x = blk(x, self.smol_gen)
            return x                                        # [B, 64, D2] (D with head_proj)

        def value_squares(self, x):
            """Per-square W/D/L/MCH logits [B, 64, 4] and WDL/MCH gates [B, 64, 2]."""
            o = self.v_out(F.gelu(self.v2(F.gelu(self.v1(self.v_norm(x))))))
            return o[..., :4], torch.sigmoid(o[..., 4:])

        @torch.no_grad()
        def value_map(self, x_in):
            """Value attribution, STM-as-white orientation: per-square
            contributions [B, 3, 8, 8] (W, D, L; WDL gate applied), WDL gates
            [B, 8, 8], and v_bias. Each square's W/D/L is centered on its own
            mean, which softmax ignores, so softmax(contributions.sum((2, 3))
            + v_bias) is the WDL forward returns. MCH is left out."""
            v, g = self.value_squares(self.trunk_forward(x_in))
            B = v.shape[0]
            g = g[..., :1]
            contrib = (v[..., :3] * g * V_SCALE).transpose(1, 2).reshape(B, 3, 8, 8)
            contrib = contrib - contrib.mean(dim=1, keepdim=True)
            return contrib, g.reshape(B, 8, 8), self.v_bias.detach()

        def forward(self, x_in):
            B = x_in.shape[0]
            x = self.trunk_forward(x_in)

            v, g = self.value_squares(x)
            wdl = (v[..., :3] * g[..., :1]).sum(dim=1) * V_SCALE + self.v_bias
            mch = (v[..., 3:] * g[..., 1:]).sum(dim=1) * V_SCALE
            if not self.mch_logit:
                mch = torch.tanh(mch)

            p = self.p_norm(x if self.p_up is None else self.p_up(x))
            fv, tv = (p + self.p2(F.gelu(self.p1(p)))).split(HD, dim=-1)
            fn, tn = self.from_dot_norm(fv), self.to_dot_norm(tv)
            # 1 / sqrt(HD) split across both sides so the fp16 bmm never sees the
            # unscaled sums
            s = HD ** -0.25
            dots_full = torch.bmm(fn * s, (tn * s).transpose(1, 2))
            dots     = dots_full.reshape(B, 64 * 64)
            dots_sub = dots_full[:, 48:56, 56:64]
            # unit-norm promo weights on the normed vectors: each term within
            # +-sqrt(HD), the same bound as the from / to dot
            pf = F.linear(fn[:, 48:56, :], F.normalize(self.promo_from.weight, dim=-1))
            pt = F.linear(tn[:, 56:64, :], F.normalize(self.promo_to.weight, dim=-1))
            promo = (dots_sub[..., None] + pf[:, :, None, :] + pt[:, None, :, :]
                     ).permute(0, 3, 2, 1).reshape(B, 192)
            policy = torch.cat(
                [dots[:, self.sl_idx[:n_main]], promo[:, self.promo_idx]], dim=-1)
            policy = policy * self.policy_scale
            return policy, wdl, mch

        def set_dropout(self, duty):
            """Each TxBlock dropout site runs with chance `duty`, flipped
            independently; off = eval mode, no kernel launched."""
            for blk in self.blocks:
                blk.attn_drop.train(random.random() < duty)
                blk.ff_drop.train(random.random() < duty)

        def project_params(self):
            """Clamp PReLU slopes and policy_scale back into range; call after each opt step."""
            if not hasattr(self, "prelu_list"):
                self.prelu_list = [m for m in self.modules() if isinstance(m, nn.PReLU)]
            with torch.no_grad():
                for m in self.prelu_list:
                    m.weight.clamp_(PRELU_MIN, PRELU_MAX)
                self.policy_scale.clamp_(POLICY_SCALE_MIN, POLICY_SCALE_MAX)

    m = M()
    if log_params:
        print(f"  PT params: {sum(p.numel() for p in m.parameters()):,}")
    return m


PT_BUILDERS: dict[str, object] = {
    "m137s_8c8t_d256_smolgen":              build_pt_m137_franken,
    "m137f_8c8t_d256_d512":                 build_pt_m137_franken,
    "m137f_8c8t_4d256_4d512":               build_pt_m137_franken,
    "m137f_8c8t_5d256_3d512":               build_pt_m137_franken,
    "m137f_4c8t_4d256_4d512":               build_pt_m137_franken,
    "m137f_4g_6d256_4d512":                 build_pt_m137_franken,
    "m137f_2g_4d256_4d512s":                build_pt_m137_franken,
    "m137f_2g_6d256_4d512s":                build_pt_m137_franken,
    "m137f_4g_8d256_2d512s":                build_pt_m137_franken,
    "m137f_4g8t_4d256_4d512":               build_pt_m137_franken,
    "m137f_4g_4d256_4d512s":                build_pt_m137_franken,
    "m137_4g10t_d256s":                    build_pt_m137_franken,
    "m137s_2g4t_d64":                       build_pt_m137_franken,
    "m12t_10d256_2d512s":                   build_pt_m137_franken,
    "m137f_2g_2d256_6d512s":                build_pt_m137_franken,
    "m137f_2g_8d512s":                      build_pt_m137_franken,
}
