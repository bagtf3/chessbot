import os
import pickle
import time
import numpy as np
import torch
import torch.nn.functional as F

from chessbot.layout import LineageLayout
from chessbot.replay_buffer import POLICY_DIM, stack_policies


def enforce_pytorch_gpu_or_die(max_tries=5, sleep_s=1.0):
    import time
    for _ in range(max_tries):
        if torch.cuda.is_available():
            print(f"[pytorch] GPU: {torch.cuda.get_device_name(0)}")
            return
        time.sleep(sleep_s)
    raise RuntimeError("PyTorch sees no CUDA GPU. Refusing to run on CPU.")


FALLBACK_ARCH = "13m-precond-conformer"

# TEMPORARY cap on how many records retrain_pt puts on the GPU at once.
# Remove once retrain moves to a streaming loader.
VRAM_CHUNK = 5120

# Dynamic LW, the pretrain LW-twiddle recipe.
# RETRAIN_LW_BASE_POLICY / RETRAIN_LW_BASE_VALUE set the policy:value RATIO.
# Both weights are then multiplied by one shared scale so the weighted total
# matches RETRAIN_LW_TARGET_POLICY_MULT * policy_ce_hat +
# RETRAIN_LW_TARGET_VALUE_MULT * value_ce_hat: the TARGET mults pin the overall
# loss LEVEL while the BASE ratio is moved (e.g. annealed toward even).
# When the TARGET mults equal the BASE values the scale is 1 and this is a
# plain fixed-weight loss. Under Adam only the ratio changes the update; the
# shared scale mostly shifts how often clip_norm bites.
# *_ce_hat are EMAs of the raw per-cycle CEs. Retrain cycles run a variable
# number of steps, so the EMA alpha is steps / RETRAIN_LW_EMA_SPAN_STEPS,
# capped at 1, keeping the pretrain span measured in steps.
RETRAIN_LW_BASE_POLICY        = 1.0
RETRAIN_LW_BASE_VALUE         = 1.0
RETRAIN_LW_TARGET_POLICY_MULT = 1.0
RETRAIN_LW_TARGET_VALUE_MULT  = 1.0
RETRAIN_LW_EMA_SPAN_STEPS     = 400

# GradScaler start and ceiling: one notch below this model's known overflow
# point, so the scaler's growth never probes into an overflow-skipped step
MAX_GRAD_SCALE = 3 * 2 ** 15
# a non-finite grad norm with a finite loss halves the scale and reruns the
# step, up to this many times; past that, or with a non-finite loss, the
# update is skipped
MAX_STEP_RETRIES = 4
# a batch with a non-finite loss is saved here (in the run dir) and skipped
INF_LOSS_DIR = "inf_loss_batches"

# Policy CE is masked to legal moves (legal = policy target > 0; every legal
# move carries a 1-visit floor). The smartgate has no loss of its own. The
# GATE_* constants are the retired illegality BCE, kept for retrain_sim.
MASK_LOGIT = -1e4
POLICY_W = 1.0
VALUE_W  = 1.0
MCH_W    = 0.5
MCH_Q_FULL = 0.9
MCH_W_FLOOR = 0.02
MCH_W_POW = 6
MCH_MATE_W = 3.0
RETRAIN_DROPOUT = 0.01
GATE_LEGAL_POS_W = 5.0
GATE_SHARE       = 0.05
GATE_W_FLOOR     = 5.0

# Macro-epoch WSD + SWA schedule (10 epochs per macro-epoch = 1 SF validation cycle).
# Straight 1-pass fit per retrain (no per-retrain patience / LR drops):
#   pos 1..2  (ep 0..1, 10..11, ...): linear rewarm  (floor -> 0.6*peak -> peak)
# Flat-LR selfplay retrain + SWA player dragger:
#   - 1 constant LR (cfg.learning_rate), never changes.
#   - SWA player (models/player.pt) updates every 40,960 samples with span 50
#     (50 * 40,960 = 2.05M sample window).
#   - Backups rotate models/trainer.pt; models/player.pt is the single live SWA player.
RETRAIN_SWA_EVERY    = 40_960
RETRAIN_SWA_SPAN     = 50      # 50 * 40,960 = 2.05M sample window

# WD hysteresis controller (matches pretrain_v2_wsd_swa_experiment.py; carries over
# pretrain WD and rolling activation / grad-norm windows into selfplay RL).
WD_MIN, WD_MAX = 0.003, 0.08
WD_ACT_LO, WD_ACT_RELAX, WD_ACT_HI = 25.0, 65.0, 90.0
WD_GN_HI = 3.8
WD_UP, WD_DOWN, WD_RELAX = 1.08, 0.90, 0.95
WD_SMA_WIN = 5
WD_COOLDOWN_SAMPLES = 6_000_000
WD_RELAX_COOLDOWN_SAMPLES = 10_000_000


class TrunkActProbe:
    """Lightweight forward hook recording max |output| across conv/tx trunk blocks."""

    def __init__(self, model):
        self.handles = []
        self.acts = {}
        trunk = ([(f"c{i}", b) for i, b in enumerate(getattr(model, "convs", []))]
                 + [(f"t{i}", b) for i, b in enumerate(getattr(model, "blocks", []))])
        for name, blk in trunk:
            self.handles.append(blk.register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def fn(_mod, _inp, out):
            v = out.detach().abs().amax().float()
            self.acts[name] = torch.maximum(self.acts[name], v) if name in self.acts else v
        return fn

    def read(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        if not self.acts:
            return None
        return float(torch.stack(list(self.acts.values())).max().item())


@torch.no_grad()
def measure_trunk_act_max(model, X_np, encoding_type, batch_size=256, max_samples=4096, device="cuda"):
    """Measure eval-mode max |trunk activation| on up to max_samples positions."""
    if X_np is None or len(X_np) == 0:
        return None
    was_training = model.training
    model.eval()
    probe = TrunkActProbe(model)
    n = min(len(X_np), max_samples)
    use_amp = (torch.device(device).type == "cuda")
    try:
        for i in range(0, n, batch_size):
            xb = x_to_device(X_np[i:i + batch_size], encoding_type, device)
            if use_amp:
                with torch.amp.autocast("cuda"):
                    model(xb)
            else:
                model(xb)
    finally:
        act_max = probe.read()
        if was_training:
            model.train()
    return act_max


def load_wd_state(layout, default_wd):
    """Load WD hysteresis state from models/wd_state.json, falling back to
    pretrain/run_state.json so selfplay RL carries over pretrain's WD and
    rolling activation/grad-norm windows seamlessly."""
    import json
    for path, src in (
        (layout.wd_state, "wd_state"),
        (os.path.join(layout.pretrain_dir, "run_state.json"), "pretrain"),
    ):
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    d = json.load(f)
                if "wd" in d:
                    return {
                        "wd": float(d["wd"]),
                        "act_window": [float(v) for v in d.get("act_window", [])[-WD_SMA_WIN:]],
                        "gn_window": [float(v) for v in d.get("gn_window", [])[-WD_SMA_WIN:]],
                        "wd_cooldown_samples": int(d.get("wd_cooldown_samples", 0)),
                    }, src
            except Exception:
                pass
    return {
        "wd": float(default_wd),
        "act_window": [],
        "gn_window": [],
        "wd_cooldown_samples": 0,
    }, "default"


def save_wd_state(layout, wd_state):
    import json
    os.makedirs(layout.models_dir, exist_ok=True)
    tmp = layout.wd_state + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(wd_state, f, indent=2)
    os.replace(tmp, layout.wd_state)


def update_retrain_wd(wd_state, opt, act_max, grad_norm, samples_seen, muon_opt=None):
    """Same downward-seeking WD hysteresis controller as pretrain:
    - act_sma > 90: +8% nudge, 6M-sample cooldown.
    - act_sma < 25 or gn_sma > 3.8: -10% step, 6M-sample cooldown.
    - act_sma < 65 and wd > WD_MIN: -5% relax, 10M-sample cooldown."""
    act_w = wd_state.setdefault("act_window", [])
    gn_w = wd_state.setdefault("gn_window", [])
    if act_max is not None and np.isfinite(act_max):
        act_w.append(float(act_max))
        if len(act_w) > WD_SMA_WIN:
            del act_w[:-WD_SMA_WIN]
    if grad_norm is not None and np.isfinite(grad_norm):
        gn_w.append(float(grad_norm))
        if len(gn_w) > WD_SMA_WIN:
            del gn_w[:-WD_SMA_WIN]

    cd_rem = max(0, int(wd_state.get("wd_cooldown_samples", 0)) - int(samples_seen))
    wd_state["wd_cooldown_samples"] = cd_rem
    if cd_rem > 0 or len(act_w) < WD_SMA_WIN or len(gn_w) < WD_SMA_WIN:
        return None

    act_sma = sum(act_w) / len(act_w)
    gn_sma = sum(gn_w) / len(gn_w)
    old_wd = float(wd_state["wd"])
    if act_sma > WD_ACT_HI:
        new_wd = min(WD_MAX, old_wd * WD_UP)
        cd = WD_COOLDOWN_SAMPLES
        why = f"act_sma {act_sma:.1f} > {WD_ACT_HI:.0f}"
    elif act_sma < WD_ACT_LO or gn_sma > WD_GN_HI:
        new_wd = max(WD_MIN, old_wd * WD_DOWN)
        cd = WD_COOLDOWN_SAMPLES
        why = f"act_sma {act_sma:.1f}, gn_sma {gn_sma:.2f}"
    elif act_sma < WD_ACT_RELAX and old_wd > WD_MIN + 1e-7:
        new_wd = max(WD_MIN, old_wd * WD_RELAX)
        cd = WD_RELAX_COOLDOWN_SAMPLES
        why = f"relax (act_sma {act_sma:.1f} < {WD_ACT_RELAX:.0f})"
    else:
        return None

    if abs(new_wd - old_wd) < 1e-7:
        return None
    wd_state["wd"] = new_wd
    wd_state["wd_cooldown_samples"] = cd
    opt.param_groups[0]["weight_decay"] = new_wd
    if muon_opt is not None:
        muon_opt.param_groups[0]["weight_decay"] = new_wd
    return f"[WD] {old_wd:.4f} -> {new_wd:.4f} ({why}, cd={cd // 1_000_000}M)"


# start vs picked weights on a training-set sample, by start-pass miss tier
TIER_CSV             = "tier_tracking.csv"
TIER_CHUNK           = 2048


def retrain_lw_state_path(model_path: str, run_dir: str) -> str:
    stem = os.path.splitext(os.path.basename(model_path))[0]
    return os.path.join(run_dir, "train_ckpts", stem + "_lw_state.pt")


def retrain_lw_ema_update(ema, raw, steps: int):
    if ema is None:
        return raw
    alpha = min(1.0, steps / RETRAIN_LW_EMA_SPAN_STEPS)
    return (1.0 - alpha) * ema + alpha * raw


def retrain_lw_from_state(lw_state: dict):
    policy_ce_hat = lw_state.get("policy_ce_hat")
    value_ce_hat  = lw_state.get("value_ce_hat")
    if policy_ce_hat is None or value_ce_hat is None:
        return RETRAIN_LW_BASE_POLICY, RETRAIN_LW_BASE_VALUE
    current_total = RETRAIN_LW_BASE_POLICY * policy_ce_hat + RETRAIN_LW_BASE_VALUE * value_ce_hat
    target_total = (
        RETRAIN_LW_TARGET_POLICY_MULT * policy_ce_hat
        + RETRAIN_LW_TARGET_VALUE_MULT * value_ce_hat
    )
    scale = target_total / current_total
    return scale * RETRAIN_LW_BASE_POLICY, scale * RETRAIN_LW_BASE_VALUE


def shorten_path(p):
    parts = p.replace("\\", "/").split("/")
    idx = next((i for i, x in enumerate(parts) if x == "selfplay_runs"), None)
    return "/".join(parts[idx:]) if idx is not None else p


def log_policy_mask_status(model):
    ph = getattr(model, "policy_head", None)
    buf = getattr(ph, "sometimes_legal", None) if ph is not None else None
    if buf is None:
        # newer architectures register never_legal directly on the model
        never = getattr(model, "never_legal", None)
        if never is not None:
            n = int((~never).sum().item())
            if n != 1858:
                print(f"[load_pt_model] never_legal: WARN expected 1858 sometimes-legal got {n}")
            return
        sl_idx = getattr(model, "sl_idx", None)
        if sl_idx is not None:
            n = int(sl_idx.shape[0])
            if n != 1858:
                print(f"[load_pt_model] sl_idx: WARN expected 1858 scatter indices got {n}")
            return
        print("[load_pt_model] policy mask: NOT FOUND (no policy_head.sometimes_legal, never_legal, or sl_idx)")
        return
    n = int(buf.sum().item())
    if n != 1858:
        print(f"[load_pt_model] policy_head.sometimes_legal: WARN expected 1858 got {n}")


def companion_pt(ts_path: str) -> str:
    """Return the state_dict companion path for a .ts file."""
    return ts_path[:-3] + ".pt"


def load_pt_model(path, log_params=False):
    """Returns (model, arch_or_None).
    .ts path: loads ScriptModule directly (no architecture dependency).
              arch read from companion .pt metadata if present.
    .pt path: loads state_dict checkpoint and rebuilds from VARIANTS.
    """
    if path.endswith(".ts"):
        pt_path = companion_pt(path)
        if os.path.exists(pt_path):
            meta = torch.load(pt_path, map_location="cpu")
            if isinstance(meta, dict) and "model" in meta:
                from chessbot.model import PT_BUILDERS, VARIANTS
                arch = meta.get("arch", FALLBACK_ARCH)
                model = PT_BUILDERS[arch](VARIANTS[arch], log_params=log_params)
                model.load_state_dict(meta["model"], strict=False)
                log_policy_mask_status(model)
                return model, arch
        # fallback: ScriptModule (inference only, no backprop)
        return torch.jit.load(path, map_location="cpu"), None
    from chessbot.model import PT_BUILDERS, VARIANTS
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict) and "model" in obj:
        state_dict = obj["model"]
        if isinstance(state_dict, torch.nn.Module):
            return state_dict, FALLBACK_ARCH
        arch = obj.get("arch", FALLBACK_ARCH)
        model = PT_BUILDERS[arch](VARIANTS[arch], log_params=log_params)
        model.load_state_dict(state_dict, strict=False)
        log_policy_mask_status(model)
        return model, arch
    if isinstance(obj, torch.nn.Module):
        return obj, FALLBACK_ARCH
    raise ValueError(f"[pytorch] unrecognized checkpoint format in {path}")


def save_pt_model(model, path, arch=None, opt=None, trace=True, quiet=False):
    """Save model.
    .ts path: TorchScript trace for inference + companion .pt state_dict for training.
    .pt path: state_dict dict only.

    trace=False writes only the companion. Nothing reads the trace on the
    selfplay path: pt_eager inference is retired and export_ts_to_onnx loads
    companion_pt() instead, because TorchScript cannot export
    aten::_native_multi_head_attention. The model is still moved and halved
    either way, so the companion is byte-identical to the traced case.
    """
    if path.endswith(".ts"):
        trace_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_fp16 = trace_device.type == "cuda"
        trace_model = model.to(trace_device).half().eval() if use_fp16 else model.to(trace_device).eval()
        if not trace:
            pt_path = companion_pt(path)
            torch.save({"model": model.state_dict(), "arch": arch}, pt_path)
            if not quiet:
                print(f"[pytorch] weights saved -> {os.path.basename(pt_path)}")
            return
        if isinstance(trace_model, torch.jit.ScriptModule):
            torch.jit.save(trace_model, path)
        else:
            from chessbot.model import VARIANTS
            cfg = VARIANTS.get(arch, {})
            if cfg.get("lc0_input", False):
                dtype = torch.float16 if use_fp16 else torch.float32
                dummy = torch.zeros(1, 112, 8, 8, dtype=dtype, device=trace_device)
            elif cfg.get("xc0h_K") is not None:
                K = cfg["xc0h_K"]
                dummy = torch.zeros(1, K * 64 + K + 3, dtype=torch.long, device=trace_device)
            else:
                dummy = torch.zeros(1, 64, dtype=torch.long, device=trace_device)
            with torch.no_grad():
                traced = torch.jit.trace(trace_model, dummy)
            torch.jit.save(traced, path)
        print(f"[pytorch] TorchScript saved -> {os.path.basename(path)}")
        pt_path = companion_pt(path)
        payload = {"model": model.state_dict(), "arch": arch}
        torch.save(payload, pt_path)
        print(f"[pytorch] companion weights saved -> {os.path.basename(pt_path)}")
        return
    payload = {"model": model.state_dict(), "arch": arch}
    if opt is not None:
        payload["opt"] = opt.state_dict()
    torch.save(payload, path)
    if not quiet:
        print(f"[pytorch] checkpoint saved -> {path}")



def pt_opt_state_path(model_path: str, run_dir: str) -> str:
    from chessbot.layout import LineageLayout
    return LineageLayout(run_dir).player_opt


def pt_scaler_state_path(model_path: str, run_dir: str) -> str:
    from chessbot.layout import LineageLayout
    return os.path.join(LineageLayout(run_dir).models_dir, "player_scaler.pt")


def decay_groups(model, wd):
    """Decoupled WD on 2D+ weights only; biases, norm gains, PReLU slopes exempt."""
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.ndim >= 2 else no_decay).append(p)
    return [{"params": decay, "weight_decay": wd},
            {"params": no_decay, "weight_decay": 0.0}]


def flat_opt_state(model, opt):
    """Per-param optimizer state in the single-group layout kept on disk."""
    flat = torch.optim.Adam(model.parameters())
    for p in model.parameters():
        if p in opt.state:
            flat.state[p] = opt.state[p]
    return flat.state_dict()


def load_opt_state(model, opt, sd, device):
    """Restore per-parameter Adam/AdamW moment buffers without overwriting
    opt's hyperparams. Handles:
      - exact param_group shape match with opt (e.g. Muon-paired 2-group AdamW
        over [adam_2d, adam_1d]),
      - 1-group flat_opt_state over all model.parameters(),
      - 2-group decay_groups(model) over all model.parameters() (filters to
        params owned by opt so Muon-owned trunk params are not injected)."""
    sd_groups = sd.get("param_groups", [])
    n_groups = len(sd_groups)
    opt_sizes = [len(g["params"]) for g in opt.param_groups]
    sd_sizes = [len(g["params"]) for g in sd_groups]
    if sd_sizes == opt_sizes:
        tmp = torch.optim.AdamW(
            [{"params": list(g["params"]), "weight_decay": 0.0} for g in opt.param_groups]
        )
    elif n_groups == 1:
        tmp = torch.optim.Adam(model.parameters())
    elif n_groups == 2:
        tmp = torch.optim.AdamW(decay_groups(model, 0.0))
    else:
        raise ValueError(f"unsupported optimizer param_groups count: {n_groups}")
    tmp.load_state_dict(sd)
    opt_params = {p for g in opt.param_groups for p in g["params"]}
    for p, param_state in tmp.state.items():
        if p in opt_params:
            opt.state[p] = param_state
    for param_state in opt.state.values():
        for k, v in param_state.items():
            if isinstance(v, torch.Tensor):
                param_state[k] = v.to(device)
        if 'step' in param_state:   # fused Adam wants step as fp32
            param_state['step'] = param_state['step'].float()


def cpu_opt_state(model, opt):
    """A CPU copy of flat_opt_state, kept beside a weights snapshot."""
    sd = flat_opt_state(model, opt)
    state = {k: {kk: (v.detach().to("cpu", copy=True) if torch.is_tensor(v) else v)
                 for kk, v in ps.items()} for k, ps in sd["state"].items()}
    return {"state": state, "param_groups": [dict(g) for g in sd["param_groups"]]}


PLAYER_SPAN = 7


def player_state_path(model_path: str, run_dir: str) -> str:
    """float32 EMA accumulator for the played model."""
    stem = os.path.splitext(os.path.basename(model_path))[0]
    return os.path.join(run_dir, "train_ckpts", stem + "_player_state.pt")


def player_model_path(model_path: str) -> str:
    """{run}_model.ts (trainer) -> {run}_model_player.ts (played)"""
    root, ext = os.path.splitext(model_path)
    return root + "_player" + ext


def update_player_ema(model_path, run_dir, model, arch, seed_state=None,
                      span=PLAYER_SPAN):
    """Fold the freshly trained weights into the played model's EMA.

    Two lineages. The trainer is model_path: retrain always resumes from it
    and the optimizer state stays paired with it, so nothing here feeds back
    into training. This writes a separate _player file that selfplay plays.

    Kept in float32 on disk. The model is fp16 and repeated 2/3:1/3 blending
    at half precision drifts, so the accumulator carries the extra bits and
    only the exported model is cast back down.
    """
    if arch is None:
        print("[swa] no arch on the loaded model, skipping EMA export")
        return None

    alpha = 2.0 / (span + 1.0)
    new = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    path = player_state_path(model_path, run_dir)
    if os.path.exists(path):
        ema = torch.load(path, map_location="cpu")
        src = "stored"
    else:
        base = seed_state if seed_state is not None else new
        ema = {k: v.detach().cpu().float() for k, v in base.items()}
        src = "seeded from pre-retrain weights"

    out = {}
    for k, v in new.items():
        # index buffers such as sl_idx are not weights -- carry, never average
        if v.dtype.is_floating_point and k in ema:
            out[k] = (1.0 - alpha) * ema[k] + alpha * v.float()
        else:
            out[k] = v.clone()

    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(out, path)

    # Only the companion .pt is written. export_ts_to_onnx never opens the
    # trace -- it loads companion_pt(ts_path) and rebuilds an eager fp16 model,
    # because TorchScript export chokes on aten::_native_multi_head_attention.
    # So tracing a _player.ts would cost a CUDA trace and 39 MB for nothing.
    played = {k: (v.half() if v.dtype.is_floating_point else v)
              for k, v in out.items()}
    out_path = companion_pt(player_model_path(model_path))
    torch.save({"model": played, "arch": arch}, out_path)
    print(f"[swa] EMA{span} alpha={alpha:.3f} ({src}) -> "
          f"{os.path.basename(out_path)}")
    return out_path


def print_patience_header(tag):
    print(f"{tag} {'b':>4}  {'ep':>4}  {'repl':>6}   {'prim':>6}   {'held':>6}   "
          f"{'thresh':>6}  {'best':>6}  {'z':>5}  {'action':<6}  lr")


def print_patience_row(tag, nb, ep, means, best, z, thresh, action, lr, marks=None):
    """One check-in row of the patience table; None prints blank and an
    unscored tracked set prints -. marks maps a means key to the + or - shown
    after its loss."""
    marks = marks or {}

    def cell(v, w, spec):
        return ("" if v is None else format(v, spec)).rjust(w)

    def loss(k, spec):
        v = means.get(k)
        return ("-" if v is None else format(v, spec)).rjust(6) + marks.get(k, " ")
    # an eval that also forced the LR drop prints its action with ** after
    # the LR
    drop = action.endswith("+drop")
    action = action.removesuffix("+drop")
    print(f"{tag} {nb:>4}  {ep:>4.2f}  {loss('replay_loss', '.3f')}  "
          f"{loss('primary_loss', '.3f')}  {loss('loss', '.4f')}  "
          f"{cell(thresh, 6, '.4f')}  {cell(best, 6, '.3f')}  {cell(z, 5, '+.2f')}  "
          f"{action:<6}  {lr:.1e}{'**' if drop else ''}")


def normalize_bounded_mean(x, lo=0.05, hi=3.0, target=1.0, iters=100, tol=1e-9):
    """Pin a weight array to mean == target while holding hard bounds [lo, hi].

    Iterative clamp-then-rescale: clamp to [lo, hi], scale toward the target mean,
    repeat.  Values pinned at a bound stay there; the interior carries the mean.
    Bounds are never violated (max cannot exceed hi, min cannot fall below lo); to
    keep the mean exact the realized extremes may sit inside the bounds.  Always
    feasible here since lo < target < hi.
    """
    x = np.clip(np.asarray(x, dtype=np.float64), lo, hi)
    for _ in range(iters):
        m = x.mean()
        if m <= 0 or abs(m - target) <= tol:
            break
        x = np.clip(x * (target / m), lo, hi)
    return x


def epoch_batch_count(n, batch_size):
    """Batches in one pass: VRAM_CHUNK chunks, each split into batches."""
    return sum(-(-min(VRAM_CHUNK, n - s) // batch_size)
               for s in range(0, n, VRAM_CHUNK))


def patience_eval_batches(epoch_batches):
    """Batch counts at which the held-out shard is scored: every EVAL_EVERY,
    plus the end of epoch 1."""
    total = epoch_batches * MAX_EPOCHS
    return sorted(set(range(EVAL_EVERY, total + 1, EVAL_EVERY)) | {epoch_batches})


def write_csv_row(cfg, name, row):
    """Append row into <lineage>/csv/<name>; columns the file lacks are added
    to its header, older rows left blank in them."""
    import csv
    from chessbot.layout import LineageLayout
    csv_dir = LineageLayout.from_config(cfg).csv_dir
    os.makedirs(csv_dir, exist_ok=True)
    path = os.path.join(csv_dir, name)
    new = not os.path.exists(path)
    fields = list(row)
    if not new:
        with open(path, newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            old = list(r.fieldnames or [])
            rows = list(r) if set(fields) - set(old) else None
        fields = old + [k for k in fields if k not in old]
        if rows is not None:
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow(row)


def legal_log_softmax(logits, target):
    """log_softmax over the moves with target > 0."""
    return F.log_softmax(logits.float().masked_fill(target <= 0, MASK_LOGIT), dim=-1)


def unpack_model_out(out):
    """(pol, val[, mch]) -> (pol, val, mch_or_None)."""
    if len(out) == 3:
        return out[0], out[1], out[2]
    return out[0], out[1], None


def mch_targets_and_weights(wdl, md):
    """Mate-distance labels (fullmoves, STM-POV, 0 = none) + WDL ->
    (mch_t float32[N] in (-1, 1), mch_w float32[N] with mean 1.0), matching
    scripts/train/pretrain_v2.py exactly."""
    from chessbot.pretrain_data import mch_target
    md_arr = np.asarray(md, dtype=np.int8)
    mch_t = mch_target(md_arr).astype(np.float32)
    q = np.abs(np.asarray(wdl, dtype=np.float32)[:, 0]
               - np.asarray(wdl, dtype=np.float32)[:, 2])
    mate = md_arr != 0
    w = np.where(
        mate, MCH_MATE_W,
        MCH_W_FLOOR + (1.0 - MCH_W_FLOOR) * np.clip(q / MCH_Q_FULL, 0.0, 1.0) ** MCH_W_POW,
    ).astype(np.float32)
    w /= max(float(w.mean()), 1e-8)
    return mch_t, w


def mch_bce_per_sample(z, mch_t, is_logit=True):
    """Per-position BCE of MCH prediction against mch_t in (-1, 1).
    Always runs in fp32 (autocast-safe even when called inside autocast)."""
    tgt = (0.5 * (mch_t + 1.0)).float()
    z_f = z.float().squeeze(-1)
    if is_logit:
        return F.binary_cross_entropy_with_logits(2.0 * z_f, tgt, reduction="none")
    prob = (0.5 * (z_f + 1.0)).clamp(1e-6, 1.0 - 1e-6)
    return -(tgt * prob.log() + (1.0 - tgt) * (1.0 - prob).log())


def prep_eval_set(arrays):
    """Dense policies, bounded-mean record weights, and optional MCH targets/weights
    for eval_set_losses."""
    if len(arrays) == 6:
        X, P, Y, vw, pw, md = arrays
        mch_t, mch_w = mch_targets_and_weights(Y, md)
    else:
        X, P, Y, vw, pw = arrays
        mch_t, mch_w = None, None
    return (X, stack_policies(P, index=None).astype(np.float16), Y,
            normalize_bounded_mean(vw).astype(np.float32),
            normalize_bounded_mean(pw).astype(np.float32),
            mch_t, mch_w)


def x_to_device(arr, encoding_type, device):
    if encoding_type == "lc0":
        x = torch.from_numpy(arr).float().to(device)
        x[:, 109] /= 99.0
        return x
    if encoding_type == "xc0-bpa":
        return torch.from_numpy(arr).to(device)
    return torch.from_numpy(arr).long().to(device)


def start_pass(model, X, P, Y, batch_size, encoding_type, keep=(), md=None, device=None):
    """One no-grad pass over a training set with the start weights. Returns
    per-record policy, value, and (when 3-head + md) MCH CE ("lp", "lv", "lm")
    and policy/value target entropies ("hp", "hv"); for the sorted record
    indices in keep, also their WDL ("wdl") and policy logits ("logits").
    Leaves the model in eval mode."""
    from torch.amp import autocast
    device = torch.device(device or "cuda")
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True
    model.to(device).eval()
    n = len(X)
    out = {k: np.empty(n, dtype=np.float64) for k in ("lp", "lv", "hp", "hv")}
    mch_t_all = mch_targets_and_weights(Y, md)[0] if md is not None else None
    keep = np.asarray(keep, dtype=np.int64)
    out["wdl"] = np.zeros((len(keep), 3), dtype=np.float32)
    out["logits"] = np.zeros((len(keep), POLICY_DIM), dtype=np.float32)
    with torch.no_grad(), autocast("cuda", enabled=use_amp):
        for i in range(0, n, batch_size):
            j = min(i + batch_size, n)
            pol, val, z = unpack_model_out(model(x_to_device(X[i:j], encoding_type, device)))
            pol, val = pol.float(), val.float()
            # fp16 targets, as prep_eval_set stores them for the check-ins
            pb = torch.from_numpy(stack_policies(P[i:j], index=None)
                                  .astype(np.float16)).float().to(device)
            yb = torch.from_numpy(Y[i:j]).float().to(device)
            for k, t, logp in (("p", pb, legal_log_softmax(pol, pb)),
                               ("v", yb, F.log_softmax(val, dim=-1))):
                out["l" + k][i:j] = (-(t * logp).sum(dim=-1)).double().cpu().numpy()
                out["h" + k][i:j] = (-(t * torch.log(t.clamp_min(1e-12))).sum(dim=-1)
                                     ).double().cpu().numpy()
            if z is not None and mch_t_all is not None:
                if "lm" not in out:
                    out["lm"] = np.empty(n, dtype=np.float64)
                mtb = torch.from_numpy(mch_t_all[i:j]).to(device)
                is_logit = bool(getattr(model, "mch_logit", False))
                out["lm"][i:j] = mch_bce_per_sample(z, mtb, is_logit=is_logit).double().cpu().numpy()
            a, b = np.searchsorted(keep, i), np.searchsorted(keep, j)
            if b > a:
                rows = torch.from_numpy(keep[a:b] - i).to(device)
                out["wdl"][a:b] = F.softmax(val[rows], dim=-1).cpu().numpy()
                out["logits"][a:b] = pol[rows].cpu().numpy()
                if z is not None:
                    if "mch" not in out:
                        out["mch"] = np.zeros(len(keep), dtype=np.float32)
                    z_rows = z[rows].float().squeeze(-1)
                    if getattr(model, "mch_logit", False):
                        z_rows = torch.tanh(z_rows)
                    out["mch"][a:b] = z_rows.cpu().numpy()
    return out


def eval_set_losses(model, s, batch_size, policy_lw, value_lw, encoding_type,
                    mch_lw=MCH_W, device=None):
    """Per-position weighted training loss on a prepped set, and the mean
    record-weighted policy and value CE. Leaves the model in eval mode."""
    lp, lv, lm = eval_set_ce(model, s, batch_size, encoding_type, device=device)
    lp *= s[4]
    lv *= s[3]
    total = policy_lw * lp + value_lw * lv
    if lm is not None and len(s) >= 7 and s[6] is not None:
        total = total + mch_lw * (lm * s[6])
    return total, lp.mean(), lv.mean()


def eval_set_ce(model, s, batch_size, encoding_type, device=None):
    """Per-position unweighted policy, value, and optional MCH CE on a prepped
    set. Leaves the model in eval mode."""
    from torch.amp import autocast
    X, P, Y = s[:3]
    mch_t_all = s[5] if len(s) >= 6 else None
    device = torch.device(device or "cuda")
    use_amp = device.type == "cuda"
    model.eval()
    lp = np.empty(len(X), dtype=np.float64)
    lv = np.empty(len(X), dtype=np.float64)
    lm = None
    with torch.no_grad(), autocast("cuda", enabled=use_amp):
        for i in range(0, len(X), batch_size):
            j = min(i + batch_size, len(X))
            pol, val, z = unpack_model_out(model(x_to_device(X[i:j], encoding_type, device)))
            pb = torch.from_numpy(P[i:j]).float().to(device)
            yb = torch.from_numpy(Y[i:j]).float().to(device)
            lp[i:j] = (-(pb * legal_log_softmax(pol, pb)).sum(dim=-1)
                       ).double().cpu().numpy()
            lv[i:j] = (-(yb * F.log_softmax(val.float(), dim=-1)).sum(dim=-1)
                       ).double().cpu().numpy()
            if z is not None and mch_t_all is not None:
                if lm is None:
                    lm = np.empty(len(X), dtype=np.float64)
                mtb = torch.from_numpy(mch_t_all[i:j]).to(device)
                is_logit = bool(getattr(model, "mch_logit", False))
                lm[i:j] = mch_bce_per_sample(z, mtb, is_logit=is_logit).double().cpu().numpy()
    return lp, lv, lm


def tier_policy_rows(logits, tgt):
    """Per record, over legal moves: KL(target || net), the net's prob on the
    target's top move and on its top 3 (top1_mass / top3_mass in the
    validation csvs), and whether the net's top move is the target's."""
    legal = tgt > 0
    z = np.where(legal, logits.astype(np.float64), -np.inf)
    z -= z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    t1 = tgt.argmax(axis=1)
    rows = np.arange(len(tgt))
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = np.where(legal, tgt * (np.log(np.maximum(tgt, 1e-12)) - logp), 0).sum(1)
    top3 = np.argpartition(-tgt, 2, axis=1)[:, :3]
    return (kl, np.exp(logp[rows, t1]),
            np.exp(np.take_along_axis(logp, top3, axis=1)).sum(axis=1),
            logp.argmax(axis=1) == t1)


def loss_summary_from_preds(wdl_pred, logits, mch_pred, Y_wdl, P_dense, md,
                            policy_lw=POLICY_W, value_lw=VALUE_W, mch_lw=MCH_W):
    """Unweighted (loss, policy, value, mch) summary from predictions.
    Uses identical math for before-training (TRT/start_pass) and after-training
    (SWA model with mch_logit=False)."""
    eps = 1e-7
    pp = np.clip(np.asarray(wdl_pred, dtype=np.float64), eps, 1.0 - eps)
    pp /= pp.sum(axis=1, keepdims=True)
    pt = np.asarray(Y_wdl, dtype=np.float64)
    val_ce = float(-np.mean(np.sum(pt * np.log(pp), axis=1)))

    legal = P_dense > 0
    z = np.where(legal, np.asarray(logits, dtype=np.float64), -np.inf)
    z -= z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    with np.errstate(invalid="ignore"):
        pol_ce = float(-np.mean(np.where(legal, P_dense * logp, 0.0).sum(axis=1)))

    mch_ce = float("nan")
    total = policy_lw * pol_ce + value_lw * val_ce
    if mch_pred is not None and md is not None and mch_lw > 0.0:
        mch_t, mch_w = mch_targets_and_weights(pt, md)
        prob_p = np.clip(0.5 * (np.asarray(mch_pred, dtype=np.float64).reshape(-1) + 1.0),
                         1e-6, 1.0 - 1e-6)
        prob_t = np.clip(0.5 * (mch_t.astype(np.float64) + 1.0), 1e-6, 1.0 - 1e-6)
        bce = -(prob_t * np.log(prob_p) + (1.0 - prob_t) * np.log(1.0 - prob_p))
        mch_ce = float((bce * mch_w.astype(np.float64)).mean())
        total = total + mch_lw * mch_ce
    return {"loss": total, "policy": pol_ce, "value": val_ce, "mch": mch_ce}


def score_post_eval(cfg, epoch, model, post_eval, batch_size,
                    policy_lw=POLICY_W, value_lw=VALUE_W, mch_lw=MCH_W,
                    tag="[retrain]", device=None, write_tiers=True):
    """Score unseen holdout C and buffer slices D.1/D.2/D.3 on the exported SWA
    model (tanh MCH), returning (stats, tier_rows). When write_tiers=True,
    writes tier_tracking.csv immediately; pass False to defer until after save."""
    from torch.amp import autocast
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = dev.type == "cuda"
    model.eval()
    stats = {}
    tier_rows = []

    def predict_subset(X_arr, P_list, Y_arr, md_arr, need_logits=False):
        n = len(X_arr)
        wdl1 = np.zeros((n, 3), dtype=np.float32)
        mch1 = np.zeros(n, dtype=np.float32)
        logits1 = np.zeros((n, POLICY_DIM), dtype=np.float16) if need_logits else None
        has_mch_out = False
        pol_ce_sum = 0.0
        with torch.no_grad():
            for i in range(0, n, TIER_CHUNK):
                j = min(i + TIER_CHUNK, n)
                lg_chunk = np.zeros((j - i, POLICY_DIM), dtype=np.float32)
                for a in range(i, j, batch_size):
                    b = min(a + batch_size, j)
                    xb = x_to_device(X_arr[a:b], cfg.encoding_type, dev)
                    if use_amp:
                        with autocast("cuda"):
                            p, v, m = unpack_model_out(model(xb))
                    else:
                        p, v, m = unpack_model_out(model(xb))
                    lg_chunk[a - i:b - i] = p.float().cpu().numpy()
                    wdl1[a:b] = F.softmax(v.float(), dim=-1).cpu().numpy()
                    if m is not None:
                        has_mch_out = True
                        mch1[a:b] = m.float().reshape(-1).cpu().numpy()
                if need_logits:
                    logits1[i:j] = lg_chunk.astype(np.float16)
                tgt = stack_policies(P_list[i:j], index=None).astype(np.float64)
                legal = tgt > 0
                z = np.where(legal, lg_chunk.astype(np.float64), -np.inf)
                z -= z.max(axis=1, keepdims=True)
                logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
                with np.errstate(invalid="ignore"):
                    pol_ce_sum += float(-np.where(legal, tgt * logp, 0.0).sum())
        eps = 1e-7
        pp = np.clip(wdl1.astype(np.float64), eps, 1.0 - eps)
        pp /= pp.sum(axis=1, keepdims=True)
        pt = np.asarray(Y_arr, dtype=np.float64)
        val_ce = float(-np.mean(np.sum(pt * np.log(pp), axis=1)))
        pol_ce = pol_ce_sum / max(1, n)
        mch_ce = float("nan")
        total = policy_lw * pol_ce + value_lw * val_ce
        if has_mch_out and md_arr is not None and mch_lw > 0.0:
            mch_t, mch_w = mch_targets_and_weights(pt, md_arr)
            prob_p = np.clip(0.5 * (mch1.astype(np.float64) + 1.0), 1e-6, 1.0 - 1e-6)
            prob_t = np.clip(0.5 * (mch_t.astype(np.float64) + 1.0), 1e-6, 1.0 - 1e-6)
            bce = -(prob_t * np.log(prob_p) + (1.0 - prob_t) * np.log(1.0 - prob_p))
            mch_ce = float((bce * mch_w.astype(np.float64)).mean())
            total = total + mch_lw * mch_ce
        summary = {"loss": total, "policy": pol_ce, "value": val_ce, "mch": mch_ce}
        return summary, wdl1, logits1, (mch1 if has_mch_out else None)

    def record_pair(prefix, before, after):
        for k in ("loss", "policy", "value", "mch"):
            if before is not None and k in before:
                stats[f"{prefix}_before_{k}"] = before[k]
            if after is not None and k in after:
                stats[f"{prefix}_after_{k}"] = after[k]

    # 1. Set C: unseen primary holdout
    hold = post_eval.get("holdout")
    if hold is not None and len(hold["X"]):
        h_after, _, _, _ = predict_subset(
            hold["X"], hold["P"], hold["Y"], hold["md"], need_logits=False)
        h_before = hold.get("before")
        record_pair("holdout", h_before, h_after)

    # 2. Set D: D.1 (primary), D.2 (replay), D.3 (last_chance) + free tier tracking
    d_set = post_eval.get("d_set")
    if d_set is not None and len(d_set["X"]):
        _, d_wdl1, d_logits1, d_mch1 = predict_subset(
            d_set["X"], d_set["P"], d_set["Y"], d_set["md"], need_logits=True)
        # Per-buffer before -> after summaries
        for buf_name, sl in d_set["slices"].items():
            a, b = sl
            if b <= a:
                continue
            p_sub = stack_policies(d_set["P"][a:b], index=None).astype(np.float64)
            aft = loss_summary_from_preds(
                d_wdl1[a:b], d_logits1[a:b],
                d_mch1[a:b] if d_mch1 is not None else None,
                d_set["Y"][a:b], p_sub,
                d_set["md"][a:b] if d_set.get("md") is not None else None,
                policy_lw=policy_lw, value_lw=value_lw, mch_lw=mch_lw,
            )
            bef = d_set["before"].get(buf_name)
            record_pair(f"d_{buf_name}", bef, aft)

        # Free tier tracking over all of D (D.1 + D.2 + D.3)
        n_d = len(d_set["X"])
        pol_keys = ("kl", "top1_mass", "top3_mass", "top1_exact")
        pol = {k: np.zeros((2, n_d)) for k in pol_keys}
        for i in range(0, n_d, TIER_CHUNK):
            j = min(i + TIER_CHUNK, n_d)
            tgt = stack_policies(d_set["P"][i:j], index=None).astype(np.float64)
            for s, lgs in enumerate((d_set["logits0"][i:j], d_logits1[i:j])):
                for k, v in zip(pol_keys, tier_policy_rows(lgs, tgt)):
                    pol[k][s, i:j] = v
        qt = d_set["Y"][:, 0] - d_set["Y"][:, 2]
        gap = [np.abs(w[:, 0] - w[:, 2] - qt) for w in (d_set["wdl0"], d_wdl1)]

        def verdict(q):
            return np.sign(np.where(np.abs(q) > 0.3, q, 0))
        vmatch = [verdict(w[:, 0] - w[:, 2]) == verdict(qt)
                  for w in (d_set["wdl0"], d_wdl1)]

        out = {}
        for head, tier in (("policy", d_set["tier_p"]), ("value", d_set["tier_v"])):
            for t, name in enumerate(d_set["names"]):
                m = tier == t
                if not np.any(m):
                    continue
                row = {"epoch": epoch, "head": head, "tier": name, "n": int(m.sum())}
                if head == "policy":
                    for k, f in (("kl", np.median), ("top1_mass", np.median),
                                 ("top3_mass", np.median), ("top1_exact", np.mean)):
                        row[k + "_before"] = round(float(f(pol[k][0, m])), 6)
                        row[k + "_after"] = round(float(f(pol[k][1, m])), 6)
                else:
                    row.update(
                        gap_before=round(float(np.median(gap[0][m])), 6),
                        gap_after=round(float(np.median(gap[1][m])), 6),
                        toward=round(float(np.mean(gap[1][m] < gap[0][m])), 6),
                        verdict_before=round(float(np.mean(vmatch[0][m])), 6),
                        verdict_after=round(float(np.mean(vmatch[1][m])), 6),
                    )
                out[head, name] = row
        cols = ["epoch", "head", "tier", "n", "kl_before", "kl_after",
                "top1_mass_before", "top1_mass_after", "top3_mass_before",
                "top3_mass_after", "top1_exact_before", "top1_exact_after",
                "gap_before", "gap_after",
                "toward", "verdict_before", "verdict_after"]
        tier_rows = [{c: row.get(c, "") for c in cols} for row in out.values()]
        if write_tiers:
            for row in tier_rows:
                write_csv_row(cfg, TIER_CSV, row)


    return stats, tier_rows


def cpu_state(model):
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def retrain_pt(model_path, X, P, Y_wdl, vwht, pwht, cfg, epoch, args,
               label="", timings=None, model=None, arch=None,
               post_eval=None, md=None):
    """Straight 1-pass Macro-WSD + SWA retrain.

    Steps trainer.pt (falling back to player.pt on epoch 0) for one full pass
    under macro_epoch_lr, updates the fp32 SWA shadow every RETRAIN_SWA_EVERY
    samples (fixed RETRAIN_SWA_SPAN), scores checkin/tiers on the SWA player,
    and atomically rotates player.pt + player_opt.pt. At the end of each
    10-epoch macro-epoch (pos == 10), snaps trainer.pt <- swa_player so the
    next cycle launches from the validated floor."""
    import copy
    from chessbot.layout import LineageLayout
    if timings is None:
        timings = {}
    tag = f"[retrain{(' ' + label) if label else ''}]"
    layout = LineageLayout.from_config(cfg)
    run_dir = layout.root
    is_lineage_player = os.path.abspath(model_path) == os.path.abspath(layout.player_model)

    t0 = time.time()
    # Intentional 1:1 model ownership (DO NOT add auto-reseed / auto-overwrite):
    # player.pt and trainer.pt (plus swa_state.pt / player_opt.pt) are managed
    # explicitly as separate artifacts. Swapping player.pt must affect ONLY
    # player.pt -- never silently reseed or discard trainer.pt, swa_state.pt,
    # or player_opt.pt based on timestamps or hashes. If an operator wants to
    # swap the trainer too, they swap trainer.pt (and sidecars) explicitly.
    if model is None:
        load_path = (layout.trainer_model
                     if is_lineage_player and os.path.exists(layout.trainer_model)
                     else model_path)
        short_model = os.path.join(
            os.path.basename(os.path.dirname(load_path)),
            os.path.basename(load_path))
        print(f"{tag} loading {short_model}")
        model, arch = load_pt_model(load_path)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    model = model.to(device).train()
    has_mch = hasattr(model, "mch_logit") and md is not None
    if has_mch:
        model.mch_logit = True
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = RETRAIN_DROPOUT
    timings['load_model'] = timings.get('load_model', 0.0) + (time.time() - t0)

    # Live SWA player dragger (loaded 1:1 from player.pt; if missing, seeded from trainer)
    swa_model = copy.deepcopy(model).eval()
    for p in swa_model.parameters():
        p.requires_grad_(False)
    restored = []
    if is_lineage_player and os.path.exists(layout.player_model):
        try:
            p_ck = torch.load(layout.player_model, map_location=device, weights_only=False)
            swa_model.load_state_dict(p_ck["model"] if isinstance(p_ck, dict) and "model" in p_ck else p_ck)
            restored.append("player_swa")
        except Exception as e:
            print(f"{tag} failed to load player.pt into SWA ({e}) - seeding from trainer")
            swa_model.load_state_dict(model.state_dict())
    model_params = list(model.parameters())
    swa_params = list(swa_model.parameters())
    swa_alpha = 2.0 / (RETRAIN_SWA_SPAN + 1.0)

    n = len(X)
    vwht = normalize_bounded_mean(vwht).astype(np.float32)
    pwht = normalize_bounded_mean(pwht).astype(np.float32)
    mch_t_all, mch_w_all = mch_targets_and_weights(Y_wdl, md) if has_mch else (None, None)

    lr = float(cfg.learning_rate)
    clip_norm = cfg.retrain_clip_norm
    wd_state, wd_src = load_wd_state(layout, cfg.retrain_weight_decay) if is_lineage_player else (
        {"wd": float(cfg.retrain_weight_decay), "act_window": [], "gn_window": [], "wd_cooldown_samples": 0},
        "default",
    )
    cur_wd = float(wd_state["wd"])
    use_muon = bool(getattr(cfg, "retrain_use_muon", True))
    grad_accum = max(1, int(getattr(cfg, "retrain_grad_accum", 4))) if use_muon else 1
    ns_steps = int(getattr(cfg, "retrain_muon_ns_steps", 5))
    muon_opt = None
    if use_muon:
        from chessbot.muon import Muon, split_muon_params
        trunk_2d, adam_2d, adam_1d = split_muon_params(model)
        opt = torch.optim.AdamW(
            [{"params": adam_2d, "weight_decay": cur_wd},
             {"params": adam_1d, "weight_decay": 0.0}],
            lr=lr, betas=(0.9, cfg.adam_beta2), fused=True,
        )
        muon_opt = Muon(
            trunk_2d, lr=lr, weight_decay=cur_wd,
            momentum=0.95, nesterov=True, ns_steps=ns_steps, rms_scale=0.2,
        )
    else:
        opt = torch.optim.AdamW(
            decay_groups(model, cur_wd), lr=lr,
            betas=(0.9, cfg.adam_beta2),
            fused=True,
        )

    opt_state_path = pt_opt_state_path(model_path, run_dir)
    if os.path.exists(opt_state_path):
        try:
            sd = torch.load(opt_state_path, map_location="cpu", weights_only=False)
            load_opt_state(model, opt, sd, device)
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.param_groups[0]["weight_decay"] = cur_wd
            restored.append("adam")
        except Exception as e:
            print(f"{tag} failed to load Adam state ({e}) - starting fresh")
    else:
        print(f"{tag} no prior Adam state - starting fresh")

    muon_opt_path = layout.muon_opt if is_lineage_player else (
        os.path.splitext(opt_state_path)[0] + "_muon.pt"
    )
    if muon_opt is not None:
        if os.path.exists(muon_opt_path):
            try:
                msd = torch.load(muon_opt_path, map_location=device, weights_only=False)
                muon_opt.load_state_dict(msd)
                for pg in muon_opt.param_groups:
                    pg["lr"] = lr
                    pg["weight_decay"] = cur_wd
                    pg["ns_steps"] = ns_steps
                restored.append("muon")
            except Exception as e:
                print(f"{tag} failed to load Muon state ({e}) - starting fresh")
        else:
            print(f"{tag} no prior Muon state - starting fresh")

    policy_lw, value_lw, mch_lw = POLICY_W, VALUE_W, (MCH_W if has_mch else 0.0)

    from torch.amp import autocast, GradScaler
    scaler = GradScaler("cuda", init_scale=MAX_GRAD_SCALE)
    scaler_state_path = pt_scaler_state_path(model_path, run_dir)
    if os.path.exists(scaler_state_path):
        try:
            sd = torch.load(scaler_state_path, map_location="cpu", weights_only=False)
            sd["scale"] = min(float(sd["scale"]), float(MAX_GRAD_SCALE))
            scaler.load_state_dict(sd)
            restored.append("scaler")
        except Exception as e:
            print(f"{tag} failed to load GradScaler state ({e}) - starting fresh")
    else:
        print(f"{tag} no prior GradScaler state - starting fresh")

    opt_tag = f"muon ga={grad_accum} ns={ns_steps}" if muon_opt is not None else "adamw"

    has_proj = hasattr(model, "project_params")

    def forward_loss(xb, pb, yb, vwb, pwb, mtb=None, mwb=None):
        with autocast("cuda"):
            policy_logits, value_out, z = unpack_model_out(model(xb))

            log_probs   = legal_log_softmax(policy_logits, pb)
            policy_loss = (-(pb * log_probs).sum(dim=-1) * pwb).mean()

            log_wdl    = F.log_softmax(value_out, dim=-1)
            value_loss = (-(yb * log_wdl).sum(dim=-1) * vwb).mean()

            loss = policy_lw * policy_loss + value_lw * value_loss
            mch_loss = torch.zeros_like(loss)
            if z is not None and mtb is not None and mwb is not None:
                mch_loss = (mch_bce_per_sample(z, mtb, is_logit=True) * mwb).mean()
                loss = loss + mch_lw * mch_loss
        return loss, policy_loss, value_loss, mch_loss

    nan_skips   = 0
    overflows   = []
    scale_start = scaler.get_scale()
    nb          = 0
    seen        = 0
    swa_accum   = 0
    swa_updates = 0
    total = value_total = policy_total = mch_total = 0.0
    steps = 0
    grad_norms = []
    clip_count = 0

    t0 = time.time()
    perm = np.random.permutation(n)
    total_micros = epoch_batch_count(n, args.batch_size)
    from concurrent.futures import ThreadPoolExecutor

    def prep_chunk_cpu(c_idx):
        return (
            X[c_idx],
            stack_policies([P[i] for i in c_idx], index=None),
            Y_wdl[c_idx],
            vwht[c_idx],
            pwht[c_idx],
            mch_t_all[c_idx] if has_mch else None,
            mch_w_all[c_idx] if has_mch else None,
        )

    accum_count = 0
    accum_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    accum_pol_t  = torch.zeros((), device=device, dtype=torch.float32)
    accum_val_t  = torch.zeros((), device=device, dtype=torch.float32)
    accum_mch_t  = torch.zeros((), device=device, dtype=torch.float32)
    opt.zero_grad(set_to_none=True)
    if muon_opt is not None:
        muon_opt.zero_grad(set_to_none=True)

    chunk_starts = list(range(0, n, VRAM_CHUNK))
    with ThreadPoolExecutor(max_workers=1) as pool:
        next_fut = (pool.submit(prep_chunk_cpu, perm[chunk_starts[0]:chunk_starts[0] + VRAM_CHUNK])
                    if chunk_starts else None)
        for ci, chunk_start in enumerate(chunk_starts):
            c_X, c_P, c_Y, c_vw, c_pw, c_mt, c_mw = next_fut.result()
            if ci + 1 < len(chunk_starts):
                ns = chunk_starts[ci + 1]
                next_fut = pool.submit(prep_chunk_cpu, perm[ns:ns + VRAM_CHUNK])
            else:
                next_fut = None

            X_t    = x_to_device(c_X, cfg.encoding_type, device)
            P_t    = torch.from_numpy(c_P).to(device, non_blocking=True)
            Y_t    = torch.from_numpy(c_Y).float().to(device, non_blocking=True)
            vwht_t = torch.from_numpy(c_vw).float().to(device, non_blocking=True)
            pwht_t = torch.from_numpy(c_pw).float().to(device, non_blocking=True)
            mt_t   = torch.from_numpy(c_mt).to(device, non_blocking=True) if has_mch else None
            mw_t   = torch.from_numpy(c_mw).to(device, non_blocking=True) if has_mch else None

            chunk_len = len(c_X)
            for start in range(0, chunk_len, args.batch_size):
                end = start + args.batch_size
                xb  = X_t[start:end]
                pb  = P_t[start:end]
                yb  = Y_t[start:end]
                vwb = vwht_t[start:end]
                pwb = pwht_t[start:end]
                mtb = mt_t[start:end] if has_mch else None
                mwb = mw_t[start:end] if has_mch else None

                loss, policy_loss, value_loss, mch_loss = forward_loss(
                    xb, pb, yb, vwb, pwb, mtb, mwb)
                scaler.scale(loss / grad_accum if grad_accum > 1 else loss).backward()
                accum_loss_t += loss.detach().float()
                accum_pol_t  += policy_loss.detach().float()
                accum_val_t  += value_loss.detach().float()
                accum_mch_t  += mch_loss.detach().float()
                accum_count += 1
                nb += 1
                seen += len(xb)
                swa_accum += len(xb)

                is_step = (accum_count >= grad_accum) or (nb >= total_micros)
                if is_step:
                    scaler.unscale_(opt)
                    if muon_opt is not None:
                        scaler.unscale_(muon_opt)
                    raw_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), clip_norm).item()
                    step_loss = accum_loss_t.item()
                    old_scale = scaler.get_scale()
                    if not (np.isfinite(raw_norm) and np.isfinite(step_loss)):
                        nan_skips += 1
                        overflows.append((nb - 1, 0, True, True))
                        scaler.step(opt)
                        if muon_opt is not None:
                            scaler.step(muon_opt)
                        scaler.update()
                    else:
                        grad_norms.append(raw_norm)
                        if raw_norm > clip_norm:
                            clip_count += 1
                        scaler.step(opt)
                        if muon_opt is not None:
                            scaler.step(muon_opt)
                        scaler.update()
                        if scaler._scale is not None:
                            scaler._scale.clamp_(max=float(MAX_GRAD_SCALE))
                        if has_proj:
                            model.project_params()
                        total        += step_loss / accum_count
                        policy_total += accum_pol_t.item() / accum_count
                        value_total  += accum_val_t.item() / accum_count
                        mch_total    += accum_mch_t.item() / accum_count
                        steps        += 1

                    # an overflow drops to the power of 2 below the old scale
                    if scaler.get_scale() < old_scale:
                        scaler.update(float(2 ** ((int(old_scale) - 1).bit_length() - 1)))

                    opt.zero_grad(set_to_none=True)
                    if muon_opt is not None:
                        muon_opt.zero_grad(set_to_none=True)
                    accum_count = 0
                    accum_loss_t.zero_()
                    accum_pol_t.zero_()
                    accum_val_t.zero_()
                    accum_mch_t.zero_()

                if swa_accum >= RETRAIN_SWA_EVERY:
                    with torch.no_grad():
                        torch._foreach_lerp_(swa_params, model_params, swa_alpha)
                    swa_accum -= RETRAIN_SWA_EVERY
                    swa_updates += 1

    gn = np.array(grad_norms)
    epoch_losses = [{
        'loss':   total        / max(1, steps),
        'policy': policy_total / max(1, steps),
        'value':  value_total  / max(1, steps),
        'mch':    mch_total    / max(1, steps) if has_mch else float('nan'),
    }]
    epoch_grad_stats = [{
        'gn_mean':   float(gn.mean())     if gn.size else float('nan'),
        'gn_median': float(np.median(gn)) if gn.size else float('nan'),
        'gn_min':    float(gn.min())      if gn.size else float('nan'),
        'gn_max':    float(gn.max())      if gn.size else float('nan'),
        'gn_clips':  clip_count,
        'gn_steps':  steps,
    }]
    timings['fit'] = timings.get('fit', 0.0) + (time.time() - t0)
    timings['samples'] = timings.get('samples', 0) + seen
    # Score C (unseen primary) and D.1/D.2/D.3 (buffer slices + free tiers)
    # on the exported SWA player with tanh MCH (matching TRT/start_pass)
    if has_mch:
        swa_model.mch_logit = False
    post_stats, tier_rows = {}, []
    if post_eval is not None:
        post_stats, tier_rows = score_post_eval(
            cfg, epoch, swa_model, post_eval, args.batch_size,
            policy_lw=policy_lw, value_lw=value_lw, mch_lw=mch_lw,
            tag=tag, device=device, write_tiers=False,
        )

    # Update WD hysteresis controller from trainer's eval-mode trunk activation max + grad norm
    wd_probe_X = post_eval.get("wd_probe_X") if post_eval else None
    probe_X = wd_probe_X if (wd_probe_X is not None and len(wd_probe_X)) else X[:10240]
    act_trunk_max = measure_trunk_act_max(
        model, probe_X, cfg.encoding_type, batch_size=args.batch_size, device=device
    )
    wd_banner = update_retrain_wd(
        wd_state, opt, act_trunk_max, epoch_grad_stats[-1]['gn_mean'],
        samples_seen=seen, muon_opt=muon_opt,
    )
    if is_lineage_player:
        save_wd_state(layout, wd_state)

    os.makedirs(os.path.dirname(opt_state_path), exist_ok=True)
    opt_state_to_save = opt.state_dict() if muon_opt is not None else flat_opt_state(model, opt)
    torch.save(scaler.state_dict(), scaler_state_path)

    if has_mch:
        model.mch_logit = False      # exported checkpoints always output tanh
        swa_model.mch_logit = False

    t0 = time.time()
    if is_lineage_player:
        # Rotate trainer.pt backups + overwrite the 1 live SWA player.pt + player_opt.pt (+ muon_opt.pt)
        tmp_trainer = layout.trainer_model + ".tmp"
        tmp_player = layout.player_model + ".tmp"
        tmp_opt = layout.player_opt + ".tmp"
        tmp_muon_opt = (layout.muon_opt + ".tmp") if muon_opt is not None else None
        save_pt_model(model, tmp_trainer, arch, trace=False, quiet=True)
        save_pt_model(swa_model, tmp_player, arch, trace=False, quiet=True)
        torch.save(opt_state_to_save, tmp_opt)
        if tmp_muon_opt is not None:
            torch.save(muon_opt.state_dict(), tmp_muon_opt)
        layout.rotate_models(
            epoch, tmp_trainer,
            tmp_player_path=tmp_player,
            tmp_opt_path=tmp_opt,
            tmp_muon_opt_path=tmp_muon_opt,
        )
    else:
        torch.save(opt_state_to_save, opt_state_path)
        if muon_opt is not None:
            torch.save(muon_opt.state_dict(), muon_opt_path)
        weights_path = companion_pt(model_path) if model_path.endswith(".ts") \
            else model_path
        bak_path = weights_path[:-3] + "_backup.pt"
        if os.path.exists(weights_path):
            try:
                os.replace(weights_path, bak_path)
            except Exception as e:
                print(f"{tag} failed to backup existing model:", e)
        save_pt_model(swa_model, model_path, arch, trace=False, quiet=True)
    if overflows:
        inf = [b for b, _, ok, _ in overflows if not ok]
        print(f"{tag} overflow {len(overflows)}: "
              f"{sum(not s for *_, s in overflows)} recovered, {nan_skips} skipped, "
              f"{sum(r for _, r, _, _ in overflows)} retries  "
              f"scale {scale_start:.0f} -> {scaler.get_scale():.0f}")
        if inf:
            print(f"{tag}   inf loss at b{', b'.join(map(str, inf))} -> "
                  f"{INF_LOSS_DIR}/")
    timings['save'] = timings.get('save', 0.0) + (time.time() - t0)
    for row in tier_rows:
        write_csv_row(cfg, TIER_CSV, row)

    out_stats = {
        'train_loss': epoch_losses[-1]['loss'],
        'train_policy_ce': epoch_losses[-1]['policy'],
        'train_value_ce': epoch_losses[-1]['value'],
        'train_mch_ce': epoch_losses[-1]['mch'],
        'lr': float(lr),
        'wd': float(wd_state['wd']),
        'act_trunk_max': float(act_trunk_max) if act_trunk_max is not None else float('nan'),
        'grad_norm_mean': epoch_grad_stats[-1]['gn_mean'],
        'grad_norm_max': epoch_grad_stats[-1]['gn_max'],
        'clips': int(clip_count),
        'nan_skips': int(nan_skips),
        'amp_scale': float(scaler.get_scale()),
    }
    out_stats.update(post_stats)
    # console only: the caller pops it before the stats reach a csv
    out_stats['report'] = {
        'opt': opt_tag,
        'loaded': [r.replace('player_swa', 'swa') for r in restored],
        'tier_rows': tier_rows,
        'wd_note': wd_banner or "",
    }
    return out_stats


def make_pt_infer(model, max_bs, encoding_type="xc0"):
    """
    Returns (model, fwd) where fwd(enc_np) -> (logits_np, wdl_np).
    logits_np: (B, 1858) raw policy logits
    wdl_np:    (B, 3) softmax WDL probabilities
    Softmax on policy, uniform_eps, prior_clip_max applied in C++ build_priors.
    """
    device = torch.device("cuda")
    model = model.to(device).half().eval()
    model = torch.jit.optimize_for_inference(model)
    is_lc0 = encoding_type == "lc0"
    is_bpa = encoding_type == "xc0-bpa"

    def base_fwd(pair):
        enc_np = pair[0]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            if is_lc0:
                # drained lc0 planes are raw uint8 (rule50 unscaled)
                enc_t = torch.from_numpy(enc_np).float().to(device)
                enc_t[:, 109] /= 99.0
                enc_t = enc_t.half()
            elif is_bpa:
                enc_t = torch.from_numpy(enc_np).to(device)
            else:
                enc_t = torch.from_numpy(enc_np).long().to(device)
            out = model(enc_t)
            if len(out) == 3:
                logits, value, mch = out
                mch_np = mch.float().reshape(-1).cpu().numpy()
            else:
                logits, value = out
                mch_np = np.zeros(enc_t.shape[0], dtype=np.float32)
        logits = logits.float()
        wdl = F.softmax(value.float(), dim=-1)
        return logits.cpu().numpy(), wdl.cpu().numpy(), mch_np

    if max_bs is None:
        return model, base_fwd

    def fwd(pair):
        enc_np = pair[0]
        B = int(enc_np.shape[0])
        if B <= max_bs:
            return base_fwd(pair)
        logits_parts, wdl_parts, mch_parts = [], [], []
        for i in range(0, B, max_bs):
            j = min(i + max_bs, B)
            lg, w, m = base_fwd((enc_np[i:j],))
            logits_parts.append(lg)
            wdl_parts.append(w)
            mch_parts.append(m)
        return (np.concatenate(logits_parts, axis=0),
                np.concatenate(wdl_parts, axis=0),
                np.concatenate(mch_parts, axis=0))

    return model, fwd


def export_ts_to_onnx(ts_path, onnx_path, encoding_type="xc0"):
    """
    Export model to ONNX with dynamic batch axis.
    Loads from companion .pt as an eager fp32 model — TorchScript export fails
    because aten::_native_multi_head_attention is not ONNX-exportable. fp32 is
    required: fp16 graph weights make TRT run the wide policy bmm in fp16, which
    overflows and collapses the policy. Precision is chosen at engine build.
    Tries dynamo first; falls back to legacy opset-18.
    """
    import onnx
    from onnx import shape_inference as onnx_si
    from chessbot.model import PT_BUILDERS, VARIANTS

    pt_path = companion_pt(ts_path)
    ckpt = torch.load(pt_path, map_location='cuda')
    arch = ckpt.get('arch', FALLBACK_ARCH)
    model = PT_BUILDERS[arch](VARIANTS[arch]).cuda().eval()
    model.load_state_dict(ckpt['model'])

    if encoding_type == "lc0":
        dummy = torch.zeros(1, 112, 8, 8, dtype=torch.float32, device='cuda')
    elif encoding_type == "xc0-bpa":
        dummy = torch.zeros(1, 1349, dtype=torch.uint8, device='cuda')
    elif encoding_type == "xc0h":
        dummy = torch.zeros(1, 393, dtype=torch.long, device='cuda')
    else:
        dummy = torch.zeros(1, 64, dtype=torch.long, device='cuda')
    with torch.no_grad():
        sample_out = model(dummy)  # verify forward pass before export
    has_mch = len(sample_out) == 3
    output_names = ['policy_logits', 'value_out', 'mch_out'] if has_mch else ['policy_logits', 'value_out']
    dynamic_axes = {
        'enc_in':        {0: 'batch'},
        'policy_logits': {0: 'batch'},
        'value_out':     {0: 'batch'},
    }
    if has_mch:
        dynamic_axes['mch_out'] = {0: 'batch'}

    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Constant folding in symbolic shape inference')
        torch.onnx.export(
            model, dummy, onnx_path,
            opset_version=18,
            input_names=['enc_in'],
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            do_constant_folding=False,
        )

    proto = onnx.load(onnx_path)
    proto = onnx_si.infer_shapes(proto)
    onnx.save(proto, onnx_path)
    del model
