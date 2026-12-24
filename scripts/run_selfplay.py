# run_selfplay.py
"""
Entry point. Usage: python run_selfplay.py <run_tag> [--quick-validation]

Everything lives in xerces.selfplay.selfplay_runner. The import sits under the
__main__ guard: spawn re-imports this script in every child, which should
load only its own target's module.
"""
import argparse
import sys

if __name__ == "__main__":
    from xerces.selfplay.selfplay_runner import run_roundless

    ap = argparse.ArgumentParser(description="Run selfplay or quick validation for a lineage.")
    ap.add_argument("run_tag", help="Lineage directory name under SP_DIR")
    ap.add_argument(
        "--quick-validation",
        action="store_true",
        help="Queue one validation batch + rescoring only (no selfplay/lc0/retrain) and exit when done",
    )
    args = ap.parse_args()
    sys.exit(run_roundless(args.run_tag, quick_validation=args.quick_validation))
