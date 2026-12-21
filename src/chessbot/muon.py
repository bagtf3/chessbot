"""Fast batched Muon optimizer (MomentUm Orthogonalized by Newton-Schulz).

Designed for hidden 2D/4D trunk weight matrices alongside AdamW on 1D params,
embeddings/stem, and output heads.

Speed optimizations:
- Tall matrices (``rows > cols``) are viewed transposed (zero-copy) so identical
  aspect pairs like ``(1024, 256)`` and ``(256, 1024)`` share one bucket and the
  Gram matrix ``X @ X^T`` is always on the shorter axis.
- Pre-allocated zero-padded bucket buffers (created once per bucket): copying
  updates in uses a single ``torch._foreach_copy_`` (zero ``F.pad``, zero
  ``torch.stack``, zero per-step allocation).
- Uses ``torch.baddbmm`` inside Newton-Schulz (3 kernels/iter instead of 8) in
  ``fp16`` on CUDA Tensor Cores (after fp32 Frobenius normalization).
- Applies updates back via ``torch._foreach_add_`` directly onto zero-copy
  canonical views of the parameters (zero transpose copies).

Scaling:
- Uses Moonshot/Kimi RMS-matched scaling ``0.2 * sqrt(max(rows, cols))`` so that
  the per-element update RMS is ``~0.2 * lr`` — matching AdamW's empirical update
  RMS and allowing direct reuse of AdamW LR and weight decay schedules.
"""

from collections import defaultdict
import math
import torch

# Standard quintic Newton-Schulz coefficients (Keller Jordan / Muon)
NS_A, NS_B, NS_C = 3.4445, -4.7750, 2.0315


def newton_schulz_batched(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Batched 5-step quintic Newton-Schulz on ``[B, R, C]`` with ``R <= C``.

    Normalizes in fp32 so Frobenius norm never underflows/overflows, then runs
    the 5 ``baddbmm`` iterations in fp16 on CUDA Tensor Cores (3 kernels/iter).
    """
    assert G.ndim == 3 and G.shape[1] <= G.shape[2]
    norm = G.flatten(1).norm(dim=1).clamp_min_(eps).view(-1, 1, 1)
    work_dtype = torch.float16 if G.is_cuda else torch.float32
    X = (G / norm).to(work_dtype)

    for _ in range(steps):
        A = torch.bmm(X, X.transpose(1, 2))
        B = torch.baddbmm(A, A, A, beta=NS_B, alpha=NS_C)
        X = torch.baddbmm(X, B, X, beta=NS_A, alpha=1.0)

    return X.to(G.dtype)


def _merge_buckets(shapes):
    """Map each canonical ``(r, c)`` (with ``r <= c``) to a merged bucket ``(R, C)``
    via zero-padding so tiny/nearby groups don't pay separate CUDA launch overhead
    without doubling FLOPs on large groups."""
    uniq = sorted(set(shapes), key=lambda rc: (rc[0] * rc[1], rc[0], rc[1]), reverse=True)
    buckets = []
    mapping = {}
    for r, c in uniq:
        best = None
        for R, C in buckets:
            if r <= R and c <= C:
                area_ratio = (R * C) / max(1, r * c)
                # Merge nearby shapes (<=1.5x area) or tiny ones (r<=64 or c<=512 into 1024)
                if area_ratio <= 1.5 or (r <= 64 and c == C) or (r == R and C <= 1024 and area_ratio <= 2.05):
                    if best is None or R * C < best[0] * best[1]:
                        best = (R, C)
        if best is None:
            buckets.append((r, c))
            mapping[(r, c)] = (r, c)
        else:
            mapping[(r, c)] = best
    return mapping


def _canon_view(t: torch.Tensor, rows: int, cols: int, trans: bool) -> torch.Tensor:
    v = t.view(rows, cols)
    return v.transpose(0, 1) if trans else v


class Muon(torch.optim.Optimizer):
    """Batched RMS-matched Muon optimizer for hidden 2D/4D trunk weight matrices."""

    def __init__(
        self,
        params,
        lr: float = 2e-4,
        weight_decay: float = 0.0328,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        rms_scale: float = 0.2,
    ):
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            rms_scale=rms_scale,
        )
        super().__init__(params, defaults)
        self._plan = None  # cached bucket plan + pre-allocated zero-padded buffers

    def _build_plan(self, params):
        canon = []
        for idx, p in enumerate(params):
            rows = p.shape[0]
            cols = p.numel() // rows
            trans = rows > cols
            r, c = (cols, rows) if trans else (rows, cols)
            p_view = _canon_view(p, rows, cols, trans)
            canon.append((idx, p, p_view, rows, cols, trans, r, c))

        bmap = _merge_buckets([(r, c) for *_, r, c in canon])
        by_bucket = defaultdict(list)
        for item in canon:
            r, c = item[6], item[7]
            by_bucket[bmap[(r, c)]].append(item)

        plan = []
        for (R, C), items in by_bucket.items():
            ref = items[0][1]
            # Pre-allocate persistent zero-padded bucket buffer; padding stays 0 forever
            buf = torch.zeros((len(items), R, C), device=ref.device, dtype=ref.dtype)
            dst_views = [buf[k, :r, :c] for k, (*_, r, c) in enumerate(items)]
            ps_all = [it[1] for it in items]
            by_c_indices = defaultdict(list)
            for k, (idx, p, p_view, rows, cols, trans, r, c) in enumerate(items):
                by_c_indices[c].append((k, p_view, r, c))
            plan.append({
                "R": R, "C": C, "buf": buf, "dst_views": dst_views,
                "items": items, "ps_all": ps_all, "by_c": dict(by_c_indices),
            })
        return plan

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            beta = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_steps = int(group["ns_steps"])
            rms_scale = float(group["rms_scale"])

            params = []
            grads = []
            bufs = []
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim < 2:
                    raise ValueError(f"Muon requires ndim >= 2, got shape {tuple(p.shape)}")
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(p)
                params.append(p)
                grads.append(p.grad)
                bufs.append(st["momentum_buffer"])

            if not params:
                continue

            plan_key = tuple(id(p) for p in params)
            if self._plan is None or getattr(self, "_plan_key", None) != plan_key:
                self._plan = self._build_plan(params)
                self._plan_key = plan_key

            # 1. Momentum buffer update: B = beta * B + G
            torch._foreach_mul_(bufs, beta)
            torch._foreach_add_(bufs, grads)

            # 2. Nesterov lookahead in-place into grads (zero extra VRAM)
            if nesterov:
                torch._foreach_add_(grads, bufs, alpha=beta)
                updates_in = grads
            else:
                updates_in = bufs

            # 3. Pre-allocated bucket copy -> batched fp16 NS -> zero-copy _foreach_add_
            for b in self._plan:
                buf = b["buf"]
                src_views = [
                    _canon_view(updates_in[idx], rows, cols, trans)
                    for idx, _, _, rows, cols, trans, _, _ in b["items"]
                ]
                torch._foreach_copy_(b["dst_views"], src_views)
                orth = newton_schulz_batched(buf, steps=ns_steps)
                if wd != 0.0:
                    torch._foreach_mul_(b["ps_all"], 1.0 - lr * wd)
                for c, entries in b["by_c"].items():
                    scale = rms_scale * math.sqrt(c)
                    p_views = [pv for _, pv, _, _ in entries]
                    o_views = [orth[k, :r, :c_] for k, _, r, c_ in entries]
                    torch._foreach_add_(p_views, o_views, alpha=-lr * scale)
                del orth

        return loss


def split_muon_params(model):
    """Partition model parameters into ``(muon_params, adam_decay, adam_no_decay)``.

    Hidden trunk 2D/4D weights (``convs.*``, ``blocks.*``, ``lift.*``, ``smol_gen*``)
    go to Muon; stem, positional embeddings, output heads, and all 1D/0D params
    stay on AdamW.
    """
    muon_params, adam_decay, adam_no_decay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2:
            adam_no_decay.append(p)
        elif name.startswith(("convs.", "blocks.", "lift.", "smol_gen")):
            muon_params.append(p)
        else:
            adam_decay.append(p)
    return muon_params, adam_decay, adam_no_decay
