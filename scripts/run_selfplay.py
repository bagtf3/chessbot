# run_selfplay.py
"""
Entry point. Usage: python run_selfplay.py <run_tag>

Everything lives in chessbot.selfplay_runner. The import sits under the
__main__ guard: spawn re-imports this script in every child, which should
load only its own target's module.
"""
import sys

if __name__ == "__main__":
    from chessbot.selfplay_runner import run_roundless

    if len(sys.argv) < 2:
        print("Usage: python run_selfplay.py <run_tag>", flush=True)
        sys.exit(1)

    sys.exit(run_roundless(sys.argv[1]))
