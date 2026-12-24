"""m137_8c8t_d256_ng, the m137_8c8t lineage's player. PyTorch only.

xc0h tokens -> 2 plain and 6 gated convs -> 4 gelu then 4 SwiGLU transformer blocks
over the 64 squares and 8 global tokens, at width 256 -> policy and WDL heads.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from xerces.models.helpers import (
    HISTORY_K, SEQ_LEN, ChessModel, ConvBlock, GatedConvBlock, TxBlock,
    add_spatial_planes, attach_policy_index, attach_spatial_planes, pack_policy,
)

WIDTH, HEADS, FF = 256, 8, 1024
POLICY_HEADS = 4
VALUE_WIDTH = 64
N_GLOBAL = 8
VOCAB = 15        # 0 empty, 1-6 us P/N/B/R/Q/K, 7-12 them P/N/B/R/Q/K, 13 ep, 14 pad
TOKEN_DIM = 18


def piece_embedding():
    """Token embedding whose rows start as sums of shared parts: a side (us / them)
    plus how the piece moves, so a queen starts as diagonal + orthogonal. Rows are
    unit length with a little noise to break ties."""
    emb = nn.Embedding(VOCAB, TOKEN_DIM)
    empty, knight, pawn, diagonal, us, orthogonal, them, king, pad = (
        torch.randn(TOKEN_DIM) for _ in range(9))
    pieces = [pawn, knight, diagonal, orthogonal, diagonal + orthogonal, king]
    rows = torch.stack([empty, *(us + p for p in pieces), *(them + p for p in pieces),
                        empty + them, pad])
    rows = rows / (rows.norm(dim=1, keepdim=True) + 1e-6)
    with torch.no_grad():
        emb.weight.copy_(rows + torch.randn_like(rows) * 0.02)
    return emb


class CrossAttention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.heads = heads

    def split(self, x):
        return x.view(x.shape[0], x.shape[1], self.heads, -1).transpose(1, 2)

    def forward(self, xq, xkv):
        a = F.scaled_dot_product_attention(
            self.split(self.q(xq)), self.split(self.k(xkv)), self.split(self.v(xkv)))
        return self.o(a.transpose(1, 2).reshape(xq.shape))


class M137Xc0h(ChessModel):
    """forward returns (policy, wdl); policy logits are unmasked."""

    def __init__(self):
        super().__init__()
        D = WIDTH
        self.xc0h_tok_emb = piece_embedding()
        self.xc0h_cast_emb = nn.Embedding(16, SEQ_LEN)
        # history frames, then rep x K, castling, stm and hmc
        self.xc0h_proj = nn.Linear(HISTORY_K * TOKEN_DIM + HISTORY_K + 3, D - 4)
        self.xc0h_proj_ln = nn.LayerNorm(D - 4)
        self.xc0h_rep_scale = nn.Parameter(torch.tensor(1.0))
        self.xc0h_stm_scale = nn.Parameter(torch.tensor(1.0))
        self.xc0h_hmc_scale = nn.Parameter(torch.tensor(1.0))
        attach_spatial_planes(self)

        self.convs = nn.ModuleList(
            [ConvBlock(D) for _ in range(2)] + [GatedConvBlock(D) for _ in range(6)])
        self.pos = nn.Parameter(torch.randn(SEQ_LEN, D) * 0.02)
        self.pos_scale = nn.Parameter(torch.tensor(1.0))
        self.global_tokens = nn.Parameter(torch.randn(1, N_GLOBAL, D) * 0.02)
        self.blocks = nn.ModuleList(
            [TxBlock(D, HEADS, FF, swiglu=False) for _ in range(4)]
            + [TxBlock(D, HEADS, FF, gate="tanh") for _ in range(4)])
        self.trunk = nn.LayerNorm(D)

        # W, D and L each read their own global token
        self.wdl_hw = nn.Linear(D, VALUE_WIDTH)
        self.wdl_hd = nn.Linear(D, VALUE_WIDTH)
        self.wdl_hl = nn.Linear(D, VALUE_WIDTH)
        self.wdl_ow = nn.Linear(VALUE_WIDTH, 1, bias=False)
        self.wdl_od = nn.Linear(VALUE_WIDTH, 1, bias=False)
        self.wdl_ol = nn.Linear(VALUE_WIDTH, 1, bias=False)

        self.from_proj = nn.Linear(D, D)
        self.from_norm = nn.LayerNorm(D)
        self.from_mha = CrossAttention(D, POLICY_HEADS)
        self.from_out = nn.Linear(D, D, bias=False)
        self.to_proj = nn.Linear(D, D)
        self.to_norm = nn.LayerNorm(D)
        self.to_mha = CrossAttention(D, POLICY_HEADS)
        self.to_out = nn.Linear(D, D, bias=False)
        self.from_dot_norm = nn.LayerNorm(D)
        self.to_dot_norm = nn.LayerNorm(D)
        self.promo_from = nn.Linear(D, 3, bias=False)
        self.promo_to = nn.Linear(D, 3, bias=False)
        attach_policy_index(self)

    def stem_forward(self, x_in):
        """[B, K*64 + K + 3] rows (frames, rep x K, castling, stm, hmc)
        -> [B, WIDTH, 8, 8]."""
        B, K = x_in.shape[0], HISTORY_K
        dtype = self.xc0h_tok_emb.weight.dtype
        frames = x_in[:, :K * 64].reshape(B, K, 64).long()
        rep = x_in[:, K * 64:K * 64 + K].to(dtype)
        castling = x_in[:, K * 64 + K].long()
        stm = x_in[:, K * 64 + K + 1].to(dtype)
        hmc = x_in[:, K * 64 + K + 2].to(dtype)

        tokens = self.xc0h_tok_emb(frames).permute(0, 2, 1, 3).reshape(B, 64, K * TOKEN_DIM)
        rep = (rep * 2.0 - 1.0).unsqueeze(1).expand(B, 64, K) * self.xc0h_rep_scale
        castling = self.xc0h_cast_emb(castling).unsqueeze(-1)
        stm = (stm * 2.0 - 1.0).view(B, 1, 1).expand(B, 64, 1) * self.xc0h_stm_scale
        hmc = (hmc / 99.0 * 2.0 - 1.0).view(B, 1, 1).expand(B, 64, 1) * self.xc0h_hmc_scale
        fused = torch.cat([tokens, rep, castling, stm, hmc], dim=-1)
        return add_spatial_planes(self, self.xc0h_proj_ln(self.xc0h_proj(fused)), WIDTH)

    def value_head(self, x):
        w = self.wdl_ow(F.gelu(self.wdl_hw(x[:, 64, :])))
        d = self.wdl_od(F.gelu(self.wdl_hd(x[:, 65, :])))
        l = self.wdl_ol(F.gelu(self.wdl_hl(x[:, 66, :])))
        return torch.cat([w, d, l], dim=-1)

    def policy_head(self, x):
        squares, shared = x[:, :64, :], x[:, 68:70, :]
        from_set = torch.cat([squares, shared, x[:, 70:71, :]], dim=1)
        to_set = torch.cat([squares, shared, x[:, 71:72, :]], dim=1)

        f = from_set + F.gelu(self.from_proj(from_set))
        fn = self.from_norm(f)
        f = f[:, :64, :] + self.from_mha(fn[:, :64, :], fn)
        f = f + self.from_out(f)
        t = to_set + F.gelu(self.to_proj(to_set))
        tn = self.to_norm(t)
        t = t[:, :64, :] + self.to_mha(tn[:, :64, :], tn)
        t = t + self.to_out(t)

        scores = torch.bmm(self.from_dot_norm(f), self.to_dot_norm(t).transpose(1, 2))
        return pack_policy(self, x.shape[0], scores * WIDTH ** -0.5,
                           self.promo_from(f[:, 48:56, :]), self.promo_to(t[:, 56:64, :]))

    def forward(self, x_in):
        B = x_in.shape[0]
        x = self.stem_forward(x_in)
        for conv in self.convs:
            x = conv(x)
        x = x.permute(0, 2, 3, 1).reshape(B, SEQ_LEN, WIDTH)
        x = x + self.pos_scale * self.pos.unsqueeze(0)
        x = torch.cat([x, self.global_tokens.expand(B, -1, -1)], dim=1)
        for block in self.blocks:
            x = block(x)
        x = self.trunk(x)
        return self.policy_head(x), self.value_head(x)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """The player checkpoint carries gate-monitor averages, which are dropped."""
        for key in [k for k in state_dict if k.startswith(prefix)
                    and k.endswith(("_mean_ema", "_std_ema", "_range_ema"))]:
            del state_dict[key]
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
