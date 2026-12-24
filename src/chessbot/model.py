"""PyTorch models for Xerces. VARIANTS holds each model's cfg, PT_BUILDERS maps
the same names to fn(cfg) -> nn.Module."""
from __future__ import annotations

SEQ_LEN    = 64
# history frames in an xc0-bpa row, as pyfastchess writes them
HISTORY_K  = 6

VARIANTS: dict[str, dict] = {
    "m13-7-8c8t-d256": dict(
        conv_filters=256, num_heads=8, ff_dim=1024, xc0h_K=6,
        n_plain=2, n_gated=6, n_ff=4, n_swiglu=4, attn_gate=True, prelu=True,
    ),
    "m13-7-8c8t-d256-ng": dict(
        conv_filters=256, num_heads=8, ff_dim=1024, xc0h_K=6,
        n_plain=2, n_gated=6, n_ff=4, n_swiglu=4, attn_gate=True, prelu=True,
        smartgate=False,
    ),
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
XC0H_VOCAB = 15   # 0=empty, 1-6 us P/N/B/R/Q/K, 7-12 them P/N/B/R/Q/K, 13=EP, 14=PAD
XC0H_DEMB  = 18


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


def attach_xc0h_stem(m, CF, K, norm_type="layernorm", n_extra=0):
    """Attach the xc0h history-token stem (input (B, K*64+K+3)) onto `m`; pair
    with xc0h_stem_forward. norm_type ("layernorm", "rms", "l1", "l1p5")
    changes xc0h_proj_ln's state dict keys. n_extra widens the projection
    for per-square features passed to xc0h_stem_forward as `extra`."""
    import torch
    import torch.nn as nn

    in_ch = K * XC0H_DEMB + K + 3 + n_extra   # frames + rep + castle + stm + hmc
    m.xc0h_tok_emb = nn.Embedding(XC0H_VOCAB, XC0H_DEMB)
    with torch.no_grad():
        d = XC0H_DEMB
        empty    = torch.randn(d); knight   = torch.randn(d)
        pawn     = torch.randn(d); diagonal = torch.randn(d)
        us       = torch.randn(d); orthogon = torch.randn(d)
        them     = torch.randn(d); king_prim= torch.randn(d)
        pad      = torch.randn(d)
        rows = [
            empty,                          # 0  empty
            us + pawn,                      # 1  us_P
            us + knight,                    # 2  us_N
            us + diagonal,                  # 3  us_B
            us + orthogon,                  # 4  us_R
            us + diagonal + orthogon,       # 5  us_Q
            us + king_prim,                 # 6  us_K
            them + pawn,                    # 7  them_P
            them + knight,                  # 8  them_N
            them + diagonal,                # 9  them_B
            them + orthogon,                # 10 them_R
            them + diagonal + orthogon,     # 11 them_Q
            them + king_prim,               # 12 them_K
            empty + them,                   # 13 EP
            pad,                            # 14 PAD
        ]
        E = torch.stack(rows)
        E = E / (E.norm(dim=1, keepdim=True) + 1e-6)
        E = E + torch.randn_like(E) * 0.02
        m.xc0h_tok_emb.weight.copy_(E)
    m.xc0h_cast_emb = nn.Embedding(16, 64)
    # project to CF-4; 4 spatial planes (ones, checkerboard, rank, file)
    # appended after the norm so LN can't destroy their constant/gradient
    # values. Each gets its own learnable scale so convs can attenuate any
    # plane toward zero if the geometry isn't useful.
    m.xc0h_proj    = nn.Linear(in_ch, CF - 4)
    m.xc0h_proj_ln = make_stem_norm(norm_type, CF - 4)

    # free learnable scales (init 1.0) for rep/stm/hmc
    m.xc0h_rep_scale     = nn.Parameter(torch.tensor(1.0))
    m.xc0h_stm_scale     = nn.Parameter(torch.tensor(1.0))
    m.xc0h_hmc_scale     = nn.Parameter(torch.tensor(1.0))
    attach_spatial_planes(m)


def xc0h_stem_forward(m, x_in, CF, K, extra=None):
    """Run the stem attached by attach_xc0h_stem; `extra` [B, 64, n_extra] is
    concatenated before the projection. Returns (B, CF, 8, 8)."""
    import torch

    B = x_in.shape[0]
    # model's running dtype (fp16 under half() inference, fp32 in training) --
    # rep/stm/hmc are cast here and run natively in that dtype throughout,
    # same as everywhere else in this model past the embed.
    dtype = m.xc0h_tok_emb.weight.dtype
    tok  = x_in[:, :K * 64].reshape(B, K, 64).long()
    rep  = x_in[:, K * 64:K * 64 + K].to(dtype)
    cast = x_in[:, K * 64 + K].long()
    stm  = x_in[:, K * 64 + K + 1].to(dtype)
    hmc  = x_in[:, K * 64 + K + 2].to(dtype)

    tok_emb = m.xc0h_tok_emb(tok)                                       # [B,K,64,d]
    tok_emb = tok_emb.permute(0, 2, 1, 3).reshape(B, 64, K * XC0H_DEMB)  # [B,64,K*d]

    # rep/stm/hmc are raw 0/1 (or unbounded for hmc) -- rescale to roughly
    # the same [-1,1] order of magnitude as the (~unit-variance) embeddings
    # so none of them get washed out or dominate at the projection below.
    # Each also gets its own free learnable scale (init 1.0).
    rep_planes = (rep * 2.0 - 1.0).unsqueeze(1).expand(B, 64, K) * m.xc0h_rep_scale
    cast_plane = m.xc0h_cast_emb(cast).unsqueeze(-1)                    # [B,64,1]
    stm_plane  = (stm * 2.0 - 1.0).view(B, 1, 1).expand(B, 64, 1) * m.xc0h_stm_scale
    hmc_plane  = (hmc / 99.0 * 2.0 - 1.0).view(B, 1, 1).expand(B, 64, 1) * m.xc0h_hmc_scale

    parts = [tok_emb, rep_planes, cast_plane, stm_plane, hmc_plane]
    if extra is not None:
        parts.append(extra)
    fused = torch.cat(parts, dim=-1)                                     # [B,64,in_ch]
    projected = m.xc0h_proj_ln(m.xc0h_proj(fused))                      # [B, 64, CF-4]
    return spatial_stem_out(m, projected, CF)


def build_pt_expandy_swiglu(cfg: dict, log_params: bool = False):
    """m13-7: xc0h stem -> plain/expandy/gated-expandy convs -> FF then SwiGLU tx
    (8 accumulators) -> wdl3 + dot policy, minus scale * sigmoid(gate_raw)
    (shut-logit, trained by the legality BCE). cfg norm: layernorm | l1p5."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import pyfastchess

    import random

    D         = cfg["conv_filters"]
    nh        = cfg.get("num_heads", 8)
    ff_dim    = cfg.get("ff_dim", 1024)
    n_plain   = cfg.get("n_plain", 0)
    n_expandy = cfg.get("n_expandy", 0)
    n_gated   = cfg.get("n_gated", 0)
    n_ff      = cfg.get("n_ff", 0)
    n_swiglu  = cfg.get("n_swiglu", 0)
    n_ffnsm   = cfg.get("n_ffnsm", 0)
    n_swiglusm = cfg.get("n_swiglusm", 0)
    SM_GROUP  = 16           # FFN_SM / SwiGLU_SM softmax group width
    groups    = cfg.get("expandy_groups", 4)
    dr        = cfg.get("dropout", 0.05)
    norm      = cfg.get("norm", "layernorm")
    norms     = {"layernorm": nn.LayerNorm, "l1p5": make_l1p5norm}
    if norm not in norms:
        raise ValueError(f"norm must be one of {sorted(norms)}, got {norm!r}")
    make_norm = norms[norm]
    PDH, POLICY_HEADS = 256, 4
    GATE_D, SMARTGATE_H = 2 * D, 1024
    GATE_MAX = 12.0          # gate_scale held in [0, GATE_MAX]
    GATE_SCALE_INIT = 1.0    # start weak; the gate earns scale once it knows legality
    GATE_BIAS_MAX = 5.0      # per-logit shut bias held in [0, GATE_BIAS_MAX]
    GATE_BIAS_INIT = 4.0     # sigmoid(4) = 0.98: starts mostly shut
    GATE_EMA_BETA = 1.0 - 1.0 / 500.0
    LEAK = 0.03
    attn_gate = cfg.get("attn_gate", False)   # SwiGLU-block SDPA out * (1 + tanh(g(xq)))
    prelu     = cfg.get("prelu", False)       # conv leaky_relus -> per-channel PReLU
    smolgen   = cfg.get("smolgen", False)     # lc0 smolgen attention bias on every tx block
    smartgate = cfg.get("smartgate", True)    # False: policy logits returned ungated
    SMOL_CH, SMOL_H, SMOL_GEN = 32, 256, 256
    PRELU_MIN, PRELU_MAX = -0.5, 0.5

    sl_idx = torch.from_numpy(
        pyfastchess.build_sometimes_legal_mask()).bool().nonzero(as_tuple=True)[0]
    n_main = int((sl_idx < 4096).sum())
    # promo grid is type*64 + to_file*8 + from_file; gather it in pyfastchess's
    # packed tail order: valid file pairs (from outer, to inner) x type (q, r, b)
    promo_idx = torch.tensor([
        t * 64 + tf * 8 + ff
        for ff in range(8) for tf in range(max(0, ff - 1), min(7, ff + 1) + 1)
        for t in range(3)])

    def norm_nchw(norm, x):
        return norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    class GateOut(nn.Module):
        """1858 shut-logits (per-logit bias) + learned scale; project() clamps
        both. A checkpoint without `shut_logit` is open-logit: negated on load."""

        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(1858, GATE_D) * 10 ** -1.5)
            self.bias = nn.Parameter(torch.full((1858,), GATE_BIAS_INIT))
            self.scale = nn.Parameter(torch.tensor(GATE_SCALE_INIT))
            self.register_buffer("shut_logit", torch.ones(()))
            self.converted = False

        def forward(self, g):
            return F.linear(g, self.weight, self.bias)

        def project(self):
            with torch.no_grad():
                self.bias.clamp_(0.0, GATE_BIAS_MAX)
                self.scale.clamp_(0.0, GATE_MAX)

        def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
            if prefix + "weight" in state_dict and prefix + "shut_logit" not in state_dict:
                state_dict[prefix + "weight"] = -state_dict[prefix + "weight"]
                b = -state_dict[prefix + "bias"]
                state_dict[prefix + "bias"] = b.expand(1858).clone()
                state_dict[prefix + "scale"] = torch.tensor(GATE_SCALE_INIT)
                state_dict[prefix + "shut_logit"] = torch.ones(())
                self.converted = True
            super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def make_act(ch):
        # PReLU at init == leaky_relu(LEAK), so a graft onto a leaky checkpoint is exact
        return nn.PReLU(ch, init=LEAK) if prelu else nn.LeakyReLU(LEAK)

    class Attention(nn.Module):
        """gate=True scales the SDPA output by 1 + tanh(g(xq)); g is zero-init, so
        the gate is exactly 1 at init (identity graft onto an ungated checkpoint).
        Gate mean/std/range per (token, channel) tracked as 500-step ag_* EMAs
        while `ema_on` (set by M.set_hotspot_scan)."""

        def __init__(self, dim, heads, gate=False):
            super().__init__()
            self.q = nn.Linear(dim, dim)
            self.k = nn.Linear(dim, dim, bias=False)   # softmax is shift-invariant per query
            self.v = nn.Linear(dim, dim)
            self.o = nn.Linear(dim, dim)
            self.g = nn.Linear(dim, dim) if gate else None
            if gate:
                nn.init.zeros_(self.g.weight)
                nn.init.zeros_(self.g.bias)
                n_tok = SEQ_LEN + 8
                self.register_buffer("ag_mean_ema", torch.ones(n_tok, dim))
                self.register_buffer("ag_std_ema", torch.zeros(n_tok, dim))
                self.register_buffer("ag_range_ema", torch.zeros(n_tok, dim))
            self.heads = heads
            self.head_dim = dim // heads
            self.ema_on = False

        def forward(self, xq, xkv, bias=None):
            bq, nq, dim = xq.shape
            nk = xkv.shape[1]
            q = self.q(xq).view(bq, nq, self.heads, self.head_dim).transpose(1, 2)
            k = self.k(xkv).view(bq, nk, self.heads, self.head_dim).transpose(1, 2)
            v = self.v(xkv).view(bq, nk, self.heads, self.head_dim).transpose(1, 2)
            mask = None if bias is None else bias.to(q.dtype)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            a = a.transpose(1, 2).reshape(bq, nq, dim)
            if self.g is not None:
                gate = 1 + torch.tanh(self.g(xq))
                if self.ema_on and self.training and torch.is_grad_enabled():
                    with torch.no_grad():
                        gh = gate.detach().half()
                        w = 1 - GATE_EMA_BETA
                        self.ag_mean_ema.lerp_(gh.mean(0).float(), w)
                        self.ag_std_ema.lerp_(gh.std(0).float(), w)
                        self.ag_range_ema.lerp_((gh.amax(0) - gh.amin(0)).float(), w)
                a = a * gate
            return self.o(a)

    class Smolgen(nn.Module):
        """Per-block half of lc0's smolgen: the 64 squares -> one gen vector per
        head; `shared` maps each to a 64x64 logit bias, zero-padded so the
        global tokens' rows and columns get none."""

        def __init__(self):
            super().__init__()
            self.compress = nn.Linear(D, SMOL_CH, bias=False)
            self.hidden = nn.Linear(SMOL_CH * SEQ_LEN, SMOL_H)
            self.hidden_norm = make_norm(SMOL_H)
            self.gen = nn.Linear(SMOL_H, nh * SMOL_GEN)
            self.gen_norm = make_norm(nh * SMOL_GEN)

        def forward(self, n, shared):
            B, T, _ = n.shape
            c = self.compress(n[:, :SEQ_LEN]).flatten(1)               # [B, 2048]
            h = self.hidden_norm(F.silu(self.hidden(c)))
            g = self.gen_norm(F.silu(self.gen(h))).view(B, nh, SMOL_GEN)
            b = shared(g).view(B, nh, SEQ_LEN, SEQ_LEN)
            return F.pad(b, (0, T - SEQ_LEN, 0, T - SEQ_LEN))

    class ConvBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = make_norm(D)
            self.c1 = nn.Conv2d(D, D, 3, padding=1)
            self.c2 = nn.Conv2d(D, D, 3, padding=1, bias=False)
            self.a1 = make_act(D)
            self.a2 = make_act(D)

        def forward(self, x):
            h = self.a1(self.c1(norm_nchw(self.norm, x)))
            return x + self.a2(self.c2(h))

    class ExpandyConvBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.n1 = make_norm(D)
            self.c1 = nn.Conv2d(D, 2 * D, 3, padding=1, groups=groups)
            self.p1 = nn.Conv2d(2 * D, D, 1, bias=False)
            self.c2 = nn.Conv2d(D, 2 * D, 3, padding=1, groups=groups)
            self.p2 = nn.Conv2d(2 * D, D, 1, bias=False)
            self.a1 = make_act(2 * D)
            self.a2 = make_act(2 * D)

        def forward(self, x):
            h = self.p1(self.a1(self.c1(norm_nchw(self.n1, x))))
            return x + self.p2(self.a2(self.c2(h)))

    class GatedExpandyConvBlock(nn.Module):
        """Gate mean/std/range per (channel, square) tracked as 500-step EMAs
        while `ema_on` (set by M.set_hotspot_scan) for the gate-health readout."""

        def __init__(self):
            super().__init__()
            self.n1 = make_norm(D)
            self.c1 = nn.Conv2d(D, 2 * D, 3, padding=1, groups=groups)
            self.p1 = nn.Conv2d(2 * D, D, 1, bias=False)
            self.c_gate = nn.Conv2d(D, D, 1)
            self.c2 = nn.Conv2d(D, 2 * D, 3, padding=1, groups=groups)
            self.p2 = nn.Conv2d(2 * D, D, 1, bias=False)
            self.a1 = make_act(2 * D)
            self.a2 = make_act(2 * D)
            self.register_buffer("gate_mean_ema", torch.full((D, 8, 8), 0.5))
            self.register_buffer("gate_std_ema", torch.full((D, 8, 8), 0.16))
            self.register_buffer("gate_range_ema", torch.zeros(D, 8, 8))
            self.ema_on = False

        def forward(self, x):
            h = self.p1(self.a1(self.c1(norm_nchw(self.n1, x))))
            gate = torch.sigmoid(self.c_gate(h))
            if self.ema_on and self.training and torch.is_grad_enabled():
                with torch.no_grad():
                    gh = gate.detach().half()
                    w = 1 - GATE_EMA_BETA
                    self.gate_mean_ema.lerp_(gh.mean(0).float(), w)
                    self.gate_std_ema.lerp_(gh.std(0).float(), w)
                    self.gate_range_ema.lerp_((gh.amax(0) - gh.amin(0)).float(), w)
            return x + gate * self.p2(self.a2(self.c2(h)))

    class MaxMonitor(nn.Module):
        """Training-only hotspot stats (max |x| and its (token, channel), per-step
        max, mean) in device buffers while `active`; read_reset() is the one host
        sync. (T, C) are the last two dims; 2-D inputs report (C,)."""

        def __init__(self):
            super().__init__()
            self.active = False
            self.has_t = True
            self.steps = 0
            self.n_act = 0
            for name in ("cur", "peak", "maxsum", "actsum"):
                self.register_buffer(name, torch.zeros(()), persistent=False)
            for name in ("cur_tc", "peak_tc"):
                self.register_buffer(
                    name, torch.zeros(2, dtype=torch.long), persistent=False)

        def forward(self, x):
            if self.active and self.training and torch.is_grad_enabled():
                with torch.no_grad():
                    xh = x.detach().half()
                    a = xh.abs().reshape(-1)
                    i = a.argmax()
                    v = a[i].float()
                    self.has_t = x.dim() >= 3
                    C = x.shape[-1]
                    T = x.shape[-2] if self.has_t else 1
                    tc = torch.stack([i // C % T, i % C])
                    self.cur_tc.copy_(torch.where(v > self.cur, tc, self.cur_tc))
                    self.cur.copy_(torch.maximum(self.cur, v))
                    self.actsum.add_(xh.mean(dtype=torch.float32))
                    self.n_act += 1

        def end_step(self):
            if self.active:
                self.peak_tc.copy_(
                    torch.where(self.cur > self.peak, self.cur_tc, self.peak_tc))
                self.peak.copy_(torch.maximum(self.peak, self.cur))
                self.maxsum.add_(self.cur)
                self.cur.zero_()
                self.steps += 1

        def read_reset(self):
            peak, maxsum, actsum, t, c = torch.cat([
                torch.stack([self.peak, self.maxsum, self.actsum]),
                self.peak_tc.float()]).tolist()
            out = (peak, maxsum / max(self.steps, 1), actsum / max(self.n_act, 1),
                   (int(t), int(c)) if self.has_t else (int(c),))
            for buf in (self.cur, self.peak, self.maxsum, self.actsum,
                        self.cur_tc, self.peak_tc):
                buf.zero_()
            self.steps = self.n_act = 0
            return out

    class TxBlockFF(nn.Module):
        def __init__(self, down_mon):
            super().__init__()
            self.n1 = make_norm(D)
            self.attn = Attention(D, nh)
            self.n2 = make_norm(D)
            self.ff1 = nn.Linear(D, ff_dim)
            self.ff2 = nn.Linear(ff_dim, D, bias=False)
            self.smol = Smolgen() if smolgen else None
            self.down_mon = down_mon
            self.attn_drop = nn.Dropout(dr)
            self.ff_drop = nn.Dropout(dr)

        def forward(self, x, smol_gen=None):
            n = self.n1(x)
            bias = self.smol(n, smol_gen) if self.smol is not None else None
            x = x + self.attn_drop(self.attn(n, n, bias))
            down_out = self.ff2(F.gelu(self.ff1(self.n2(x))))
            self.down_mon(down_out)
            return x + self.ff_drop(down_out)

    class TxBlockFFNSM(nn.Module):
        """FF block whose activation is a softmax over each token's ff_dim
        hidden units in groups of SM_GROUP."""

        def __init__(self, down_mon):
            super().__init__()
            self.n1 = make_norm(D)
            self.attn = Attention(D, nh)
            self.n2 = make_norm(D)
            self.ff1 = nn.Linear(D, ff_dim)
            self.ff2 = nn.Linear(ff_dim, D, bias=False)
            self.smol = Smolgen() if smolgen else None
            self.down_mon = down_mon
            self.attn_drop = nn.Dropout(dr)
            self.ff_drop = nn.Dropout(dr)

        def forward(self, x, smol_gen=None):
            n = self.n1(x)
            bias = self.smol(n, smol_gen) if self.smol is not None else None
            x = x + self.attn_drop(self.attn(n, n, bias))
            B, T, _ = x.shape
            h = self.ff1(self.n2(x)).view(B, T, ff_dim // SM_GROUP, SM_GROUP)
            down_out = self.ff2(h.softmax(dim=-1).reshape(B, T, ff_dim))
            self.down_mon(down_out)
            return x + self.ff_drop(down_out)

    class TxBlockSwiGLU(nn.Module):
        def __init__(self, down_mon):
            super().__init__()
            self.n1 = make_norm(D)
            self.attn = Attention(D, nh, gate=attn_gate)
            self.n2 = make_norm(D)
            self.gate = nn.Linear(D, 4 * D)
            self.up = nn.Linear(D, 4 * D)
            self.down = nn.Linear(4 * D, D, bias=False)
            self.smol = Smolgen() if smolgen else None
            self.down_mon = down_mon
            self.attn_drop = nn.Dropout(dr)
            self.ff_drop = nn.Dropout(dr)

        def forward(self, x, smol_gen=None):
            n = self.n1(x)
            bias = self.smol(n, smol_gen) if self.smol is not None else None
            x = x + self.attn_drop(self.attn(n, n, bias))
            n = self.n2(x)
            down_out = self.down(F.silu(self.gate(n)) * self.up(n))
            self.down_mon(down_out)
            return x + self.ff_drop(down_out)

    class TxBlockSwiGLUSM(nn.Module):
        """SwiGLU block with a grouped softmax on the gate: per token, each of
        the SM_GROUP-wide groups softly picks among its up values. Scaled by
        SM_GROUP so a uniform gate passes up through unchanged."""

        def __init__(self, down_mon):
            super().__init__()
            self.n1 = make_norm(D)
            self.attn = Attention(D, nh, gate=attn_gate)
            self.n2 = make_norm(D)
            self.gate = nn.Linear(D, 4 * D)
            self.up = nn.Linear(D, 4 * D)
            self.down = nn.Linear(4 * D, D, bias=False)
            self.smol = Smolgen() if smolgen else None
            self.down_mon = down_mon
            self.attn_drop = nn.Dropout(dr)
            self.ff_drop = nn.Dropout(dr)

        def forward(self, x, smol_gen=None):
            n = self.n1(x)
            bias = self.smol(n, smol_gen) if self.smol is not None else None
            x = x + self.attn_drop(self.attn(n, n, bias))
            B, T, _ = x.shape
            n = self.n2(x)
            g = self.gate(n).view(B, T, -1, SM_GROUP).softmax(dim=-1)
            v = self.up(n).view(B, T, -1, SM_GROUP)
            down_out = self.down((SM_GROUP * g * v).reshape(B, T, 4 * D))
            self.down_mon(down_out)
            return x + self.ff_drop(down_out)

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            attach_xc0h_stem(self, D, cfg["xc0h_K"], norm_type=norm)
            self.convs = nn.ModuleList(
                [ConvBlock() for _ in range(n_plain)]
                + [ExpandyConvBlock() for _ in range(n_expandy)]
                + [GatedExpandyConvBlock() for _ in range(n_gated)])

            self.pos = nn.Parameter(torch.randn(SEQ_LEN, D) * 0.02)
            self.pos_scale = nn.Parameter(torch.tensor(1.0))
            self.global_tokens = nn.Parameter(torch.randn(1, 8, D) * 0.02)
            self.ff_down_mon = MaxMonitor()
            self.swiglu_down_mon = MaxMonitor()
            self.res_mon = MaxMonitor()
            self.blocks = nn.ModuleList(
                [TxBlockFF(self.ff_down_mon) for _ in range(n_ff)]
                + [TxBlockFFNSM(self.ff_down_mon) for _ in range(n_ffnsm)]
                + [TxBlockSwiGLU(self.swiglu_down_mon) for _ in range(n_swiglu)]
                + [TxBlockSwiGLUSM(self.swiglu_down_mon)
                   for _ in range(n_swiglusm)])
            # one 256 -> 64x64 generator shared by every block; zero-init so the
            # bias is exactly 0 at init (identity graft onto a no-smolgen checkpoint)
            self.smol_gen = None
            if smolgen:
                self.smol_gen = nn.Linear(SMOL_GEN, SEQ_LEN * SEQ_LEN, bias=False)
                nn.init.zeros_(self.smol_gen.weight)
            self.trunk = make_norm(D)

            # wdl3: acc0/acc1/acc2 each feed an independent W/D/L head
            vh = 64   # per-head readout width; gives each W/D/L head real capacity
            self.wdl_hw = nn.Linear(D, vh, bias=True)
            self.wdl_hd = nn.Linear(D, vh, bias=True)
            self.wdl_hl = nn.Linear(D, vh, bias=True)
            self.wdl_ow = nn.Linear(vh, 1, bias=False)
            self.wdl_od = nn.Linear(vh, 1, bias=False)
            self.wdl_ol = nn.Linear(vh, 1, bias=False)

            self.from_proj = nn.Linear(D, PDH)
            self.from_norm = make_norm(PDH)
            self.from_mha = Attention(PDH, POLICY_HEADS)
            self.from_out = nn.Linear(PDH, PDH, bias=False)
            self.to_proj = nn.Linear(D, PDH)
            self.to_norm = make_norm(PDH)
            self.to_mha = Attention(PDH, POLICY_HEADS)
            self.to_out = nn.Linear(PDH, PDH, bias=False)
            self.from_dot_norm = make_norm(PDH)
            self.to_dot_norm = make_norm(PDH)
            self.promo_from = nn.Linear(PDH, 3, bias=False)
            self.promo_to = nn.Linear(PDH, 3, bias=False)

            if smartgate:
                self.gate_ff1 = nn.Linear(GATE_D, SMARTGATE_H)
                self.gate_ff2 = nn.Linear(SMARTGATE_H, GATE_D, bias=False)
                self.gate_norm = make_norm(GATE_D)
                self.gate_out = GateOut()
                with torch.no_grad():
                    self.gate_ff2.weight.normal_(std=10 ** -1.5)
                self.gate_raw = None
            self.dot_raw_mon = MaxMonitor()
            self.register_buffer("sl_idx", sl_idx)
            self.register_buffer("promo_idx", promo_idx, persistent=False)

        def forward(self, x_in):
            B = x_in.shape[0]
            x = xc0h_stem_forward(self, x_in, D, cfg["xc0h_K"])
            for blk in self.convs:
                x = blk(x)
            board = x.permute(0, 2, 3, 1).reshape(B, SEQ_LEN, D)
            x = board + self.pos_scale * self.pos.unsqueeze(0)
            x = torch.cat([x, self.global_tokens.expand(B, -1, -1)], dim=1)
            for blk in self.blocks:
                x = blk(x, self.smol_gen)
            self.res_mon(x)
            x = self.trunk(x)
            w = self.wdl_ow(F.gelu(self.wdl_hw(x[:, 64, :])))   # acc0
            d = self.wdl_od(F.gelu(self.wdl_hd(x[:, 65, :])))   # acc1
            l = self.wdl_ol(F.gelu(self.wdl_hl(x[:, 66, :])))   # acc2
            wdl = torch.cat([w, d, l], dim=-1)

            from_set = torch.cat([x[:, :64, :], x[:, 68:70, :], x[:, 70:71, :]], dim=1)
            to_set   = torch.cat([x[:, :64, :], x[:, 68:70, :], x[:, 71:72, :]], dim=1)
            f_proj = from_set + F.gelu(self.from_proj(from_set))
            fn     = self.from_norm(f_proj)
            f_base = f_proj[:, :64, :] + self.from_mha(fn[:, :64, :], fn)
            fv     = f_base + self.from_out(f_base)
            t_proj = to_set + F.gelu(self.to_proj(to_set))
            tn     = self.to_norm(t_proj)
            t_base = t_proj[:, :64, :] + self.to_mha(tn[:, :64, :], tn)
            tv     = t_base + self.to_out(t_base)
            dots_raw = torch.bmm(self.from_dot_norm(fv), self.to_dot_norm(tv).transpose(1, 2))
            self.dot_raw_mon(dots_raw)
            dots_full = dots_raw * (PDH ** -0.5)
            dots      = dots_full.reshape(B, 64 * 64)
            dots_sub  = dots_full[:, 48:56, 56:64]
            pf = self.promo_from(fv[:, 48:56, :])
            pt = self.promo_to(tv[:, 56:64, :])
            promo = (dots_sub[..., None] + pf[:, :, None, :] + pt[:, None, :, :]
                     ).permute(0, 3, 2, 1).reshape(B, 192)
            policy = torch.cat(
                [dots[:, self.sl_idx[:n_main]], promo[:, self.promo_idx]], dim=-1)
            if not smartgate:
                return policy, wdl

            gi   = torch.cat([x[:, 67, :], x[:, 68, :]], dim=-1)
            down = self.gate_ff2(F.gelu(self.gate_ff1(gi)))
            g    = self.gate_norm(gi + down)
            self.gate_raw = self.gate_out(g)
            gate = self.gate_out.scale * torch.sigmoid(self.gate_raw)
            return policy - gate, wdl

        def hotspot_monitors(self):
            return {
                "policy_dot": self.dot_raw_mon,
                "ff_down": self.ff_down_mon,
                "swiglu_down": self.swiglu_down_mon,
                "residual": self.res_mon,
            }

        def set_dropout(self, duty):
            """Each TxBlock dropout site runs with chance `duty`, flipped
            independently; off = eval mode, no kernel launched."""
            for blk in self.blocks:
                blk.attn_drop.train(random.random() < duty)
                blk.ff_drop.train(random.random() < duty)

        def project_params(self):
            """Clamp constrained params back into range; call after each opt step."""
            if smartgate:
                self.gate_out.project()
            if not hasattr(self, "prelu_list"):
                self.prelu_list = [m for m in self.modules() if isinstance(m, nn.PReLU)]
            with torch.no_grad():
                for m in self.prelu_list:
                    m.weight.clamp_(PRELU_MIN, PRELU_MAX)

        if smartgate:
            def gate_param_stats(self):
                """(gate bias min, mean, max, gate scale). Host sync, print cadence only."""
                b = self.gate_out.bias.detach().float()
                return tuple(torch.stack([b.min(), b.mean(), b.max(),
                                          self.gate_out.scale.detach().float()]).tolist())

        def set_hotspot_scan(self, on):
            for mon in self.hotspot_monitors().values():
                mon.active = on
            for m in self.modules():
                if hasattr(m, "ema_on"):
                    m.ema_on = on

        def hotspot_end_step(self):
            """Close one training step on every monitor. No host sync."""
            for mon in self.hotspot_monitors().values():
                mon.end_step()

        def hotspot_stats(self):
            """Reads and resets every monitor (host sync, print cadence only).
            Returns name -> (abs max, avg per-step max, signed act mean,
            (T, C) or (C,) of abs max)."""
            return {k: mon.read_reset() for k, mon in self.hotspot_monitors().items()}

    m = M()
    if log_params:
        print(f"  PT params: {sum(p.numel() for p in m.parameters()):,}")
    return m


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
    "m13-7-8c8t-d256":                      build_pt_expandy_swiglu,
    "m13-7-8c8t-d256-ng":                   build_pt_expandy_swiglu,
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
