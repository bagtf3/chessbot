#!/usr/bin/env python3
"""model_variant_speed_test_pt.py

PT eager and ORT+TensorRT fp16 speed tests for xc0h policy+value models.

Models (CONV_MODELS): model.VARIANTS names, each on its cfg "encoding".
  m13-7-8c8t-d256          -- prod, xc0h
  m137f_*, m137s_*         -- build_pt_m137_franken: 64 tokens, smolgen
                              tx blocks, split from / to policy, gated
                              spatial WDL + tanh MCH, no smartgate; m137s
                              stays at 256 (head_proj)
PT eager runs too but only ORT TRT goes in the summary table.
Encodings, fed in their smallest working dtype:
  xc0h     -- int32 (B, 393): history tokens, rep, castling, stm, hmc
  xc0ha    -- uint8 (B, 1161): the xc0h row then 12x64 attack counts
  xc0-bpa  -- uint8 (B, 1349): byte-packed piece bit planes, attack counts, meta

Flags:
  --dry-run              Build models, print param counts + shape checks, skip speed test
  --skip-trt             Skip ORT+TensorRT
  --skip-convpure        Skip the model list
  --batch-sizes    Space-separated list (default: 16 32 64 256)
"""

import os
import gc
import time
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import math
from chessbot.model import VARIANTS, PT_BUILDERS, ATTACK_WIDTH, encoding_width

SEQ_LEN    = 64
ENC_VOCAB  = 21
POLICY_DIM = 4288

N_WARMUP = 50
N_ITERS  = 100
SEED     = 0

TRT_CACHE    = os.path.join(os.path.expanduser("~"), ".cache", "conv_chess_trt", "speed_test_cache")
CSV_RESULTS  = os.path.join(TRT_CACHE, "speed_results.csv")

DEFAULT_BATCH_SIZES = [16, 32, 64, 256]

MODEL_NAMES = [
    "m13-7-8c8t-d256",
    "m137s_8c8t_d256_smolgen",
    "m137s_4g10t_d256s",
    "m137f_4g_8d256_2d512s",
    "m12t_10d256_2d512s",
]
# pyfastchess leaf rows are uint8; xc0h tokens go in as int32
ENC_DTYPES = {"xc0h": np.int32, "xc0ha": np.uint8, "xc0-bpa": np.uint8}

# (label, builder, cfg, onnx stem, input dtype) -- all emit 1858/3 heads
# (m137f adds a 1-wide MCH), so one loop covers them.
CONV_MODELS = []
for name in MODEL_NAMES:
    enc = VARIANTS[name].get("encoding", "xc0h")
    dt = ENC_DTYPES[enc]
    tag = f"{enc}-{np.dtype(dt).name}"
    CONV_MODELS.append((f"{name} {tag}", PT_BUILDERS[name], VARIANTS[name],
                        f"{name}_{tag}", dt))

# rough targets from the design spec; reported alongside the real count
EXPECTED_PARAMS = {}


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--dry-run",       action="store_true")
    p.add_argument("--clear-cache",   nargs="?", const="soft", default=None,
                   choices=["soft", "all"], metavar="all",
                   help="Delete .engine/.onnx files (bare) or everything incl. CSV (all)")
    p.add_argument("--skip-trt",      action="store_true")
    p.add_argument("--skip-convpure", action="store_true", default=False)
    p.add_argument("--batch-sizes",   nargs="+", type=int, default=DEFAULT_BATCH_SIZES, metavar="B")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def random_tokens(batch_size, vocab=ENC_VOCAB):
    return np.random.randint(0, vocab, (batch_size, SEQ_LEN), dtype=np.int32)


def random_lc0_features(batch_size):
    """(B, 112, 8, 8) uint8, matching board_to_lc0_features's raw output (rule50
    unscaled). Preprocessing (float cast + rule50/99) happens at the model boundary,
    same as production (see make_pt_infer's is_lc0 branch)."""
    return np.random.randint(0, 2, (batch_size, 112, 8, 8), dtype=np.uint8)


def lc0_trt_preprocess(enc_np):
    """Raw uint8 lc0 planes -> float32, rule50 (plane 109) /99, cast to float16 --
    the ONNX graph's input is already-preprocessed float16, matching
    train_pytorch.export_ts_to_onnx's lc0 dummy convention."""
    x = enc_np.astype(np.float32)
    x[:, 109] /= 99.0
    return x.astype(np.float16)


def random_xc0h_tokens(batch_size, K):
    """(B, K*64+K+3) int32, matching board.history_tokens(K)'s flat layout:
    K frames of 64 slim tokens (vocab 0..14) + K repetition flags (0/1)
    + castling (0..15) + stm (0/1) + hmc (0..99ish)."""
    n = K * 64 + K + 3
    out = np.zeros((batch_size, n), dtype=np.int32)
    out[:, :K * 64]          = np.random.randint(0, 15, (batch_size, K * 64))
    out[:, K * 64:K * 64 + K] = np.random.randint(0, 2, (batch_size, K))
    out[:, K * 64 + K]        = np.random.randint(0, 16, batch_size)
    out[:, K * 64 + K + 1]    = np.random.randint(0, 2, batch_size)
    out[:, K * 64 + K + 2]    = np.random.randint(0, 100, batch_size)
    return out


def random_xc0ha_row(batch_size, K):
    """(B, K*65+3+768): the xc0h row then attack counts."""
    atk = np.random.randint(0, 4, (batch_size, ATTACK_WIDTH))
    return np.concatenate([random_xc0h_tokens(batch_size, K), atk], axis=1)


def random_xc0bpa_row(batch_size, K):
    """(B, K*96+768+5), pyfastchess xc0-bpa layout: packed bit planes, attack
    counts, hmc, ep square (64 = none), rep/stm bits, castling, frames present."""
    P = K * 96
    out = np.zeros((batch_size, P + ATTACK_WIDTH + 5), dtype=np.uint8)
    out[:, :P] = np.random.randint(0, 256, (batch_size, P))
    out[:, P:P + ATTACK_WIDTH] = np.random.randint(0, 4, (batch_size, ATTACK_WIDTH))
    for i, hi in enumerate((100, 65, 1 << (K + 1), 16, 1 << (K - 1))):
        out[:, P + ATTACK_WIDTH + i] = np.random.randint(0, hi, batch_size)
    return out


INPUT_FNS = {"xc0h": random_xc0h_tokens, "xc0ha": random_xc0ha_row,
             "xc0-bpa": random_xc0bpa_row}


def load_results_csv():
    """Returns {(label, params): {batch_size: {latency_ms, throughput}}}"""
    import csv
    if not os.path.exists(CSV_RESULTS):
        return {}
    data = {}
    with open(CSV_RESULTS, newline="") as f:
        for row in csv.DictReader(f):
            key = (row["label"], int(row["params"]))
            b   = int(row["batch_size"])
            data.setdefault(key, {})[b] = {
                "latency_ms": float(row["latency_ms"]),
                "throughput": float(row["throughput"]),
            }
    return data


def save_results_csv(label, params, results):
    """Append rows for (label, params) to CSV; writes header if file is new."""
    import csv
    write_header = not os.path.exists(CSV_RESULTS)
    with open(CSV_RESULTS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["label", "params", "batch_size", "latency_ms", "throughput"])
        if write_header:
            w.writeheader()
        for b, v in sorted(results.items()):
            w.writerow({"label": label, "params": params, "batch_size": b,
                        "latency_ms": v["latency_ms"], "throughput": v["throughput"]})


def rewrite_results_csv(csv_data):
    """Fully overwrites CSV_RESULTS from the in-memory {(label,params): {bs:{...}}}
    dict -- used after dropping stale rows, unlike save_results_csv which only
    appends."""
    import csv
    with open(CSV_RESULTS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["label", "params", "batch_size", "latency_ms", "throughput"])
        w.writeheader()
        for (label, params), results in csv_data.items():
            for b, v in sorted(results.items()):
                w.writerow({"label": label, "params": params, "batch_size": b,
                            "latency_ms": v["latency_ms"], "throughput": v["throughput"]})


def cleanup_stale_artifacts(label, stem, current_params, csv_data):
    """Removes ONNX/engine/profile files and CSV rows left over from a
    previous param count for this label -- happens whenever an architecture
    edit changes shapes but the label/stem stays the same, since the ONNX
    filename and CSV key both embed the param count.
    """
    import glob
    import re
    import hashlib

    stale_onnx = []
    for onnx_path in glob.glob(os.path.join(TRT_CACHE, f"{stem}_*.onnx")):
        m = re.match(rf"^{re.escape(stem)}_(\d+)\.onnx$", os.path.basename(onnx_path))
        if m and int(m.group(1)) != current_params:
            stale_onnx.append((onnx_path, int(m.group(1))))

    for onnx_path, old_params in stale_onnx:
        h = hashlib.sha256()
        with open(onnx_path, "rb") as fh:
            while True:
                chunk = fh.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        prefix = f"bench_{h.hexdigest()[:12]}"
        os.remove(onnx_path)
        print(f"  [cleanup] {label}: removed stale onnx (params={old_params:,})")
        for extra in glob.glob(os.path.join(TRT_CACHE, f"{prefix}_*")):
            os.remove(extra)
            print(f"  [cleanup] {label}: removed stale {os.path.basename(extra)}")

    # CSV labels always carry a "  PT eager" / "  ORT TRT" suffix (see
    # run_or_cached), never the bare label passed in here
    suffixed = (f"{label}  PT eager", f"{label}  ORT TRT")
    stale_keys = [k for k in csv_data if k[0] in suffixed and k[1] != current_params]
    for k in stale_keys:
        del csv_data[k]
    if stale_keys:
        rewrite_results_csv(csv_data)
        print(f"  [cleanup] {label}: dropped {len(stale_keys)} stale CSV param-group(s)")


def display_cached_result(label, cached, batch_sizes):
    """Print speed_test-style table from cached data; return result dict."""
    print(f"\n  {'-'*56}")
    print(f"  {label}  (cached)")
    print(f"  {'batch':<7} {'latency_ms':>12} {'samples/s':>13}")
    print(f"  {'-'*7} {'-'*12} {'-'*13}")
    out = {}
    for b in batch_sizes:
        if b in cached:
            v = cached[b]
            print(f"  {b:<7} {v['latency_ms']:>12.2f} {v['throughput']:>13.0f}")
            out[b] = v
    return out


# ---------------------------------------------------------------------------
# Inference wrappers
# ---------------------------------------------------------------------------

def make_pt_eager_infer(model, device, is_lc0=False):
    model = model.half().to(device).eval()

    def infer(enc_np):
        with torch.no_grad():
            if is_lc0:
                # raw uint8 lc0 planes -> float, rule50 (plane 109) /99 at the
                # model-input boundary, matching train_pytorch.make_pt_infer
                x = torch.from_numpy(enc_np).float().to(device)
                x[:, 109] /= 99.0
                x = x.half()
            else:
                x = torch.from_numpy(enc_np).to(device)
            return tuple(o.float().cpu().numpy() for o in model(x))

    return infer


POLICY_1858 = 1858
OUTPUT_NAMES = ["policy_logits", "value_out", "mch_out"]
OUTPUT_WIDTHS = [POLICY_1858, 3, 1]


def verify_outputs(model, device, label, batch=4, input_fn=None):
    """Forward a small batch and check the head shapes.

    Returns (ok, outs_np, enc_np) so the caller can reuse the same inputs for
    the PT-vs-export comparison.
    """
    input_fn = input_fn or random_tokens
    enc_np = input_fn(batch)
    m = model.half().to(device).eval()
    with torch.no_grad():
        outs = m(torch.from_numpy(enc_np).to(device))
    outs_np = [o.float().cpu().numpy() for o in outs]

    ok = True
    for name, width, o in zip(OUTPUT_NAMES, OUTPUT_WIDTHS, outs_np):
        if o.shape != (batch, width):
            print(f"  [SHAPE] {label}: {name} {o.shape}, expected {(batch, width)}")
            ok = False
    if not all(np.isfinite(o).all() for o in outs_np):
        print(f"  [NAN] {label}: non-finite outputs")
        ok = False
    if ok:
        shapes = "  ".join(f"{n} {o.shape}" for n, o in zip(OUTPUT_NAMES, outs_np))
        print(f"  shapes ok: {shapes}  (finite)")
    return ok, outs_np, enc_np


def compare_pt_vs_export(pt_outs, infer_fn, enc_np, label):
    """Max/mean absolute difference between the eager and exported paths."""
    try:
        e_outs = infer_fn(enc_np)
    except Exception as e:
        print(f"  [ERROR] {label} export comparison: {e}")
        return None
    out = {}
    for name, po, eo in zip(OUTPUT_NAMES, pt_outs, e_outs):
        d = np.abs(eo - po)
        print(f"  PT vs export  {name:<13}: max {d.max():.4e}  mean {d.mean():.4e}")
        out[f"{name}_max"], out[f"{name}_mean"] = float(d.max()), float(d.mean())
    return out


def export_to_onnx(model, device, onnx_path, dummy=None):
    import warnings
    import onnx
    from onnx import shape_inference as onnx_si
    print(f"  Exporting to ONNX (opset 18) ...")
    model = model.half().to(device).eval()
    if dummy is None:
        dummy = torch.zeros(1, SEQ_LEN, dtype=torch.long, device=device)
    else:
        dummy = dummy.to(device)
    with torch.no_grad():
        names = OUTPUT_NAMES[:len(model(dummy))]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Constant folding in symbolic shape inference')
        torch.onnx.export(
            model, dummy, onnx_path,
            opset_version=18,
            input_names=["enc_in"],
            output_names=names,
            dynamic_axes={n: {0: "batch"} for n in ["enc_in"] + names},
            do_constant_folding=False,
        )
    proto = onnx.load(onnx_path)
    proto = onnx_si.infer_shapes(proto)
    onnx.save(proto, onnx_path)
    sz_mb = os.path.getsize(onnx_path) / 1024 / 1024
    print(f"  ONNX export done ({sz_mb:.1f} MB)")


def make_trt_infer(onnx_path, cache_dir, max_bs=512, input_shape="64", preprocess_fn=None):
    """input_shape: profile shape suffix after the batch dim, e.g. "64",
    "112x8x8", or "393" (xc0h-K6's flat width). preprocess_fn(enc_np) -> np.ndarray
    ready for session.run; defaults to a plain int64 cast (xc0/xc0h token inputs).
    lc0 needs float32->rule50/99->float16, matching train_pytorch.make_pt_infer."""
    import hashlib
    import tensorrt
    import onnxruntime as ort

    if preprocess_fn is None:
        preprocess_fn = lambda x: x.astype(np.int64)

    h = hashlib.sha256()
    with open(onnx_path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    prefix = f"bench_{h.hexdigest()[:12]}"

    ort.set_default_logger_severity(3)
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.log_severity_level = 3

    trt_opts = {
        "trt_engine_cache_enable":  True,
        "trt_engine_cache_path":    cache_dir,
        "trt_engine_cache_prefix":  prefix,
        "trt_fp16_enable":          True,
        "trt_force_timing_cache":   True,
        "trt_max_workspace_size":   4 * 1024 * 1024 * 1024,
        "trt_profile_min_shapes":   f"enc_in:1x{input_shape}",
        "trt_profile_opt_shapes":   f"enc_in:{max_bs}x{input_shape}",
        "trt_profile_max_shapes":   f"enc_in:{max_bs}x{input_shape}",
        "trt_timing_cache_enable":  True,
        "trt_timing_cache_path":    cache_dir,
    }

    engines = [f for f in os.listdir(cache_dir) if f.startswith(prefix) and f.endswith(".engine")]
    cached  = bool(engines)
    print(f"  [trt] {'loading cached engine' if cached else 'no cache, compiling...'}")

    providers = [("TensorrtExecutionProvider", trt_opts)]
    t0      = time.perf_counter()
    session = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=providers)
    elapsed = time.perf_counter() - t0
    active  = session.get_providers()[0]
    if active != "TensorrtExecutionProvider":
        raise RuntimeError(f"[trt] expected TensorrtExecutionProvider but got {active}")
    print(f"  [trt] ready in {elapsed:.1f}s")

    def infer(enc_np):
        return session.run(None, {"enc_in": preprocess_fn(enc_np)})

    return infer, session


# ---------------------------------------------------------------------------
# Speed test
# ---------------------------------------------------------------------------

def speed_test(label, infer_fn, batch_sizes, input_fn=random_tokens):
    print(f"\n  {'-'*56}")
    print(f"  {label}")
    print(f"  warmup={N_WARMUP}  iters={N_ITERS}")
    print(f"  {'batch':<7} {'latency_ms':>12} {'samples/s':>13}")
    print(f"  {'-'*7} {'-'*12} {'-'*13}")
    results = {}
    for b in batch_sizes:
        inp = input_fn(b)
        for _ in range(N_WARMUP):
            infer_fn(inp)
        t0 = time.perf_counter()
        for _ in range(N_ITERS):
            infer_fn(inp)
        elapsed = time.perf_counter() - t0
        avg_s   = elapsed / N_ITERS
        tput    = b / avg_s
        print(f"  {b:<7} {avg_s*1000:>12.2f} {tput:>13.0f}")
        results[b] = {"latency_ms": round(avg_s * 1000, 3), "throughput": round(tput, 1)}
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def print_summary_table(all_results, batch_sizes):
    TABLE_BS = sorted(batch_sizes)
    if not TABLE_BS or not all_results:
        return
    col_w = 12
    label_w = max(len(k) for k in all_results) + 2
    header = f"  {'model/backend':<{label_w}}" + "".join(f"{'bs='+str(b):>{col_w}}" for b in TABLE_BS)
    print(f"\n{'='*60}")
    print(f"  samples/s summary")
    print(f"  {'-'*(label_w + col_w * len(TABLE_BS))}")
    print(header)
    print(f"  {'-'*(label_w + col_w * len(TABLE_BS))}")
    # sort by bs=256 throughput, fastest first; fall back to the largest batch
    # actually run when 256 isn't in the sweep. Rows missing it sink to the end.
    sort_bs = 256 if 256 in TABLE_BS else TABLE_BS[-1]

    def sort_key(item):
        val = item[1].get(sort_bs, {}).get("throughput")
        return (val is None, -(val or 0))

    for label, res in sorted(all_results.items(), key=sort_key):
        row = f"  {label:<{label_w}}"
        for b in TABLE_BS:
            val = res.get(b, {}).get("throughput")
            row += f"{int(val):>{col_w},}" if val is not None else f"{'--':>{col_w}}"
        print(row)
    print(f"  {'-'*(label_w + col_w * len(TABLE_BS))}")


def main():
    import shutil
    args   = parse_args()
    bs     = args.batch_sizes
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.clear_cache:
        if os.path.exists(TRT_CACHE):
            if args.clear_cache == "all":
                shutil.rmtree(TRT_CACHE)
            else:
                for fname in os.listdir(TRT_CACHE):
                    if fname.endswith((".engine", ".onnx")):
                        os.remove(os.path.join(TRT_CACHE, fname))
            print(f"Cleared cache ({args.clear_cache}): {TRT_CACHE}")
    os.makedirs(TRT_CACHE, exist_ok=True)

    print(f"PyTorch device: {device}")
    print(f"TRT cache:      {TRT_CACHE}")

    csv_data    = load_results_csv()
    all_results = {}

    def run_or_cached(lbl, infer_fn, params, input_fn=random_tokens):
        hit = csv_data.get((lbl, params))
        if hit and all(b in hit for b in bs):
            return display_cached_result(lbl + " [fp16]", hit, bs)
        result = speed_test(lbl + " [fp16]", infer_fn, bs, input_fn=input_fn)
        save_results_csv(lbl, params, result)
        return result

    # everything in CONV_MODELS: same xc0h stem, same 1858/3 heads (plus MCH
    # on m137f), so one loop covers them all
    if not args.skip_convpure:
        for label, builder, cfg, stem, in_dtype in CONV_MODELS:
            print(f"\n{'='*60}")
            print(f"  {label}")
            # same seed for the eager and export builds, so the PT vs export
            # check compares identical weights
            torch.manual_seed(SEED)
            model = builder(cfg)
            params = sum(q.numel() for q in model.parameters())
            trainable = sum(q.numel() for q in model.parameters() if q.requires_grad)
            print(f"  params: {params:,}  (trainable {trainable:,})")
            cleanup_stale_artifacts(label, stem, params, csv_data)
            exp = EXPECTED_PARAMS.get(label)
            if exp:
                print(f"  spec estimate: ~{exp:,}  "
                      f"(delta {params - exp:+,}, {100.0 * (params - exp) / exp:+.2f}%)")

            gen = INPUT_FNS[cfg.get("encoding", "xc0h")]
            conv_input_fn = lambda b: gen(b, cfg["xc0h_K"]).astype(in_dtype)
            width = encoding_width(cfg)
            ok, pt_outs, enc_np = verify_outputs(
                model, device, label, input_fn=conv_input_fn)
            if not ok:
                print(f"  [SKIP] {label}: output verification failed")
                del model; gc.collect(); torch.cuda.empty_cache()
                continue

            if args.dry_run:
                del model; gc.collect(); torch.cuda.empty_cache()
                continue

            try:
                print(f"\n  Building {label} PT eager ...")
                eager = make_pt_eager_infer(model, device)
                lbl = f"{label}  PT eager"
                all_results[lbl] = run_or_cached(
                    lbl, eager, params, input_fn=conv_input_fn)
                del eager
            except Exception as e:
                print(f"  [ERROR] {label} PT eager: {e}")
            del model; gc.collect(); torch.cuda.empty_cache()

            if args.skip_trt:
                continue
            try:
                lbl = f"{label}  ORT TRT"
                onnx_path = os.path.join(TRT_CACHE, f"{stem}_{params}.onnx")
                if not os.path.exists(onnx_path):
                    dummy = torch.from_numpy(conv_input_fn(1))
                    torch.manual_seed(SEED)
                    export_to_onnx(builder(cfg), device, onnx_path, dummy=dummy)
                else:
                    print(f"  [TRT] ONNX cached: {onnx_path}")
                trt_fn, trt_sess = make_trt_infer(
                    onnx_path, TRT_CACHE, max_bs=max(bs),
                    input_shape=str(width), preprocess_fn=lambda x: x)
                compare_pt_vs_export(pt_outs, trt_fn, enc_np, label)
                all_results[lbl] = run_or_cached(
                    lbl, trt_fn, params, input_fn=conv_input_fn)
                del trt_sess; gc.collect()
            except Exception as e:
                print(f"  [ERROR] {label} TRT: {e}")

    if args.dry_run:
        print("\n  Dry run complete.")
        return

    print_summary_table(
        {k: v for k, v in all_results.items() if "PT eager" not in k}, bs)
    print("\nDone.")


if __name__ == "__main__":
    main()
