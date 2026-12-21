"""Temporary val_test* lineages: fork a lineage, test against the fork, delete it.

A val_test lineage is a copy of a source lineage (models, buffers, staging,
csv, game indices, run game logs, trt cache, config) re-pointed at itself, so
experiments there never read from or write to the source. pretrain/ is always
left out: selfplay never reads it. The source is
snapshotted before the copy and checked after it: it must come out
byte-for-byte unmodified. val_test* lineages are temporary by design:
create, test, learn, delete.

Usage:
  python scripts/val_test.py create <source_lineage> [--name val_test]
  python scripts/val_test.py delete [--name val_test] --yes
"""
import argparse
import json
import os
import pickle
import shutil
import sys

from chessbot.config import Config
from chessbot.layout import LineageLayout

PREFIX = "val_test"
PRETRAIN_DIR = "pretrain"
# text files re-pointed at the fork and scanned for leftover source paths;
# runs/ holds binary game logs and buffers/ holds sample shards, both skipped
TEXT_SUFFIXES = (".json", ".jsonl", ".yaml", ".yml", ".csv", ".txt")
SKIP_DIRS = ("runs", "buffers")


def runs_dir():
    return Config.selfplay_dir


def check_name(name):
    if not name.startswith(PREFIX):
        sys.exit(f"[val_test] refusing: {name!r} is not a {PREFIX}* lineage")


def snapshot(root):
    """{relative path: (size, mtime_ns)} for every file under root."""
    out = {}
    for d, _, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            st = os.stat(p)
            out[os.path.relpath(p, root)] = (st.st_size, st.st_mtime_ns)
    return out


def path_forms(path):
    """The ways a lineage dir appears inside files: forward-slash, raw and
    JSON-escaped."""
    forms = [json.dumps(path)[1:-1], path, path.replace("\\", "/")]
    return [f.encode() for f in dict.fromkeys(forms)]


def text_files(root):
    """Relative paths of re-pointable text files outside SKIP_DIRS."""
    out = []
    for d, dirs, files in os.walk(root):
        if d == root:
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for f in files:
            if f.endswith(TEXT_SUFFIXES):
                out.append(os.path.relpath(os.path.join(d, f), root))
    return sorted(out)


def fix_config(layout, name):
    """run_tag, init_model and previous_run_tag, edited line by line so the
    rest of the yaml is untouched."""
    p = layout.config_yaml
    lines = open(p, encoding="utf-8").read().split("\n")
    seen = set()
    for i, line in enumerate(lines):
        if line.startswith("run_tag:"):
            lines[i] = f"run_tag: {name}"
            seen.add("run_tag")
        elif line.startswith("init_model:"):
            lines[i] = f"init_model: {layout.player_model}"
        elif line.startswith("previous_run_tag:"):
            lines[i] = "previous_run_tag: null"
    if "run_tag" not in seen:
        lines.insert(0, f"run_tag: {name}")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def repoint_files(dst, src, files):
    """Replace the source lineage dir with dst inside the given files."""
    counts = {}
    pairs = list(zip(path_forms(src), path_forms(dst)))
    for rel in files:
        p = os.path.join(dst, rel)
        data = open(p, "rb").read()
        n = 0
        for old, new in pairs:
            n += data.count(old)
            data = data.replace(old, new)
        if n:
            with open(p, "wb") as f:
                f.write(data)
            counts[rel] = n
    return counts


def fix_lc0_backlog(layout):
    """Queued lc0 probes carry a pickled lc0 replay config of the source;
    the runner reloads them as they are, so they get the fork's."""
    p = layout.lc0_backlog_file
    if not os.path.exists(p):
        return 0
    from chessbot.lc0_replay import create_lc0_replay_config
    lc0_cfg = create_lc0_replay_config(Config.from_yaml(layout.config_yaml))
    with open(p, "rb") as f:
        specs = pickle.load(f)
    specs = [s._replace(cfg=lc0_cfg) for s in specs]
    with open(p, "wb") as f:
        pickle.dump(specs, f, protocol=pickle.HIGHEST_PROTOCOL)
    return len(specs)


def leftover_refs(dst, src):
    """Text files in the fork that still mention the source lineage dir."""
    hits = []
    for rel in text_files(dst):
        data = open(os.path.join(dst, rel), "rb").read()
        if any(form in data for form in path_forms(src)):
            hits.append(rel)
    return hits


def create(src_tag, name):
    check_name(name)
    src_layout = LineageLayout(os.path.join(runs_dir(), src_tag))
    layout = LineageLayout(os.path.join(runs_dir(), name))
    src, dst = src_layout.root, layout.root
    if not os.path.isfile(src_layout.config_yaml):
        sys.exit(f"[val_test] no lineage at {src}")
    if not os.path.isfile(src_layout.player_model):
        sys.exit(f"[val_test] {src} has no models/player.pt")
    if os.path.exists(dst):
        sys.exit(f"[val_test] {dst} already exists; delete it first")

    before = snapshot(src)
    def skip(d, names):
        top = os.path.normcase(d) == os.path.normcase(src)
        return {PRETRAIN_DIR} if top else set()

    n_copy = sum(1 for k in before if k.split(os.sep)[0] != PRETRAIN_DIR)
    print(f"[val_test] copying {src} -> {dst} ({n_copy} files, pretrain/ skipped)",
          flush=True)
    shutil.copytree(src, dst, copy_function=shutil.copy2, ignore=skip)
    # Copy only the tiny pretrain/run_state.json (for val_files), never the GB checkpoints
    src_state = os.path.join(src_layout.pretrain_dir, "run_state.json")
    if os.path.isfile(src_state):
        os.makedirs(layout.pretrain_dir, exist_ok=True)
        shutil.copy2(src_state, os.path.join(layout.pretrain_dir, "run_state.json"))

    fix_config(layout, name)
    counts = repoint_files(dst, src, text_files(dst))
    n_backlog = fix_lc0_backlog(layout)

    cfg = Config.from_yaml(layout.config_yaml)
    got = LineageLayout.from_config(cfg)
    same = os.path.normcase(got.root) == os.path.normcase(dst)
    if cfg.run_tag != name or not same or not os.path.isfile(got.player_model):
        sys.exit(f"[val_test] config check failed: run_tag {cfg.run_tag}, "
                 f"lineage {got.root}")
    if snapshot(src) != before:
        sys.exit(f"[val_test] SOURCE CHANGED during the copy: {src}")

    print(f"[val_test] config: run_tag {cfg.run_tag}, "
          f"previous_run_tag {cfg.previous_run_tag}")
    print(f"[val_test] player: {got.player_model}")
    for rel, n in counts.items():
        print(f"[val_test] {rel}: {n} source paths re-pointed")
    print(f"[val_test] lc0_backlog.pkl: {n_backlog} probes given {name}'s "
          f"lc0 config")
    left = leftover_refs(dst, src)
    if left:
        print(f"[val_test] WARNING: still mention {src}: {', '.join(left)}")
    print(f"[val_test] source {src_tag} verified unchanged ({len(before)} files)")


def delete(name, yes):
    check_name(name)
    dst = os.path.join(runs_dir(), name)
    if os.path.dirname(os.path.abspath(dst)) != os.path.abspath(runs_dir()):
        sys.exit(f"[val_test] refusing: {dst} is not directly under {runs_dir()}")
    if not os.path.isdir(dst):
        sys.exit(f"[val_test] nothing at {dst}")
    n = len(snapshot(dst))
    if not yes:
        sys.exit(f"[val_test] would delete {dst} ({n} files); rerun with --yes")
    shutil.rmtree(dst)
    print(f"[val_test] deleted {dst} ({n} files)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("source")
    c.add_argument("--name", default=PREFIX)
    d = sub.add_parser("delete")
    d.add_argument("--name", default=PREFIX)
    d.add_argument("--yes", action="store_true")
    args = ap.parse_args()
    if args.cmd == "create":
        create(args.source, args.name)
    else:
        delete(args.name, args.yes)
