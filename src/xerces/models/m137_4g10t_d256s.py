"""m137_4g10t_d256s, the production model.

xc0-bpa rows -> 4 split-gate convs -> 10 SwiGLU transformer blocks with smolgen,
all at width 256 -> policy, WDL and MCH heads.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from xerces.models.helpers import (
    SEQ_LEN, SMOL_GEN, ChessModel, SplitGateConvBlock, TxBlock, attach_policy_index,
    attach_stem, pack_policy, stem_forward,
)

VALUE_WIDTH = 64
V_SCALE = SEQ_LEN ** -0.5              # summed squares scaled back to one square's spread
POLICY_RANGE = (10.0, 25.0)            # bounds of the largest possible policy logit


class M137(ChessModel):
    """forward returns (policy, wdl, mch). Policy logits are unmasked, so training
    masks illegal moves in the loss. With mch_logit set, mch is the pre-tanh logit."""

    def __init__(self, width=256, policy_width=512, heads=8, ff=1024,
                 n_convs=4, n_blocks=10):
        super().__init__()
        self.width = width
        self.half = policy_width // 2
        self.mch_logit = False

        attach_stem(self, width)
        self.convs = nn.ModuleList([SplitGateConvBlock(width) for _ in range(n_convs)])
        self.pos = nn.Parameter(torch.randn(SEQ_LEN, width) * 0.02)
        self.pos_scale = nn.Parameter(torch.tensor(1.0))
        self.blocks = nn.ModuleList([
            TxBlock(width, heads, ff, gate="sigmoid", smolgen=True)
            for _ in range(n_blocks)])
        self.smol_gen = nn.Linear(SMOL_GEN, SEQ_LEN * SEQ_LEN, bias=False)

        # per square: W, D, L and MCH logits, then the WDL and MCH gates
        self.v_norm = nn.LayerNorm(width)
        self.v1 = nn.Linear(width, self.half)
        self.v2 = nn.Linear(self.half, VALUE_WIDTH)
        self.v_out = nn.Linear(VALUE_WIDTH, 6)
        self.v_bias = nn.Parameter(torch.zeros(3))

        # one residual MLP, split into from / to halves
        self.p_up = nn.Linear(width, policy_width)
        self.p_norm = nn.LayerNorm(policy_width)
        self.p1 = nn.Linear(policy_width, policy_width)
        self.p2 = nn.Linear(policy_width, policy_width, bias=False)
        # no gains: every from . to score stays within +-sqrt(half)
        self.from_dot_norm = nn.LayerNorm(self.half, elementwise_affine=False)
        self.to_dot_norm = nn.LayerNorm(self.half, elementwise_affine=False)
        self.promo_from = nn.Linear(self.half, 3, bias=False)
        self.promo_to = nn.Linear(self.half, 3, bias=False)
        self.policy_scale = nn.Parameter(torch.tensor(1.0))
        attach_policy_index(self)

    def trunk_forward(self, x_in):
        """Input rows -> [B, 64, width]."""
        B = x_in.shape[0]
        x = stem_forward(self, x_in, self.width)
        for conv in self.convs:
            x = conv(x)
        x = x.permute(0, 2, 3, 1).reshape(B, SEQ_LEN, self.width)
        x = x + self.pos_scale * self.pos.unsqueeze(0)
        for block in self.blocks:
            x = block(x, self.smol_gen)
        return x

    def value_squares(self, x):
        """Per-square W/D/L/MCH logits [B, 64, 4] and WDL/MCH gates [B, 64, 2]."""
        o = self.v_out(F.gelu(self.v2(F.gelu(self.v1(self.v_norm(x))))))
        return o[..., :4], torch.sigmoid(o[..., 4:])

    def value_head(self, x):
        v, g = self.value_squares(x)
        wdl = (v[..., :3] * g[..., :1]).sum(dim=1) * V_SCALE + self.v_bias
        mch = (v[..., 3:] * g[..., 1:]).sum(dim=1) * V_SCALE
        return wdl, mch if self.mch_logit else torch.tanh(mch)

    def policy_head(self, x, B):
        p = self.p_norm(self.p_up(x))
        from_sq, to_sq = (p + self.p2(F.gelu(self.p1(p)))).split(self.half, dim=-1)
        from_sq, to_sq = self.from_dot_norm(from_sq), self.to_dot_norm(to_sq)
        # 1 / sqrt(half) split across both sides, so fp16 never sees the unscaled sums
        s = self.half ** -0.25
        scores = torch.bmm(from_sq * s, (to_sq * s).transpose(1, 2))
        # unit-norm weights keep the promotion terms within the same bound
        pf = F.linear(from_sq[:, 48:56, :], F.normalize(self.promo_from.weight, dim=-1))
        pt = F.linear(to_sq[:, 56:64, :], F.normalize(self.promo_to.weight, dim=-1))
        return pack_policy(self, B, scores, pf, pt) * self.policy_scale

    def forward(self, x_in):
        x = self.trunk_forward(x_in)
        wdl, mch = self.value_head(x)
        return self.policy_head(x, x_in.shape[0]), wdl, mch

    @torch.no_grad()
    def value_map(self, x_in):
        """Value attribution, STM-as-white: per-square W, D, L contributions
        [B, 3, 8, 8], WDL gates [B, 8, 8], and v_bias. Each square is centered on
        its own mean, which softmax ignores, so softmax(contributions.sum((2, 3))
        + v_bias) is the WDL forward returns."""
        v, g = self.value_squares(self.trunk_forward(x_in))
        B = v.shape[0]
        g = g[..., :1]
        contrib = (v[..., :3] * g * V_SCALE).transpose(1, 2).reshape(B, 3, 8, 8)
        contrib = contrib - contrib.mean(dim=1, keepdim=True)
        return contrib, g.reshape(B, 8, 8), self.v_bias.detach()

    def project_params(self):
        super().project_params()
        lo, hi = (r / self.half ** 0.5 for r in POLICY_RANGE)
        with torch.no_grad():
            self.policy_scale.clamp_(min(1.0, lo), max(1.0, hi))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Checkpoints without a policy_scale load with it at its initial value."""
        key = prefix + "policy_scale"
        if key not in state_dict:
            state_dict = {**state_dict, key: self.policy_scale.detach().clone()}
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
