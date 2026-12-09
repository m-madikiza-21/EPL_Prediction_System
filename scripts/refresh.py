"""One command to refresh everything and get the next fixtures' analysis.

  python -m scripts.refresh            # ingest -> features -> predict upcoming -> export dashboard DB (~3-6 min)
  python -m scripts.refresh --full     # also re-run the walk-forward backtest (slower, ~10-30 min)
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    print("\n>>>", "python -m", " ".join(args), flush=True)
    if subprocess.run([sys.executable, "-m", *args], cwd=ROOT).returncode != 0:
        sys.exit(f"Step failed: {' '.join(args)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="also redo the walk-forward backtest")
    ap.add_argument("--fast", action="store_true", help="fewer ML models (quicker)")
    ap.add_argument("--lineups", action="store_true", help="also fetch confirmed lineups (needs API_FOOTBALL_KEY)")
    args = ap.parse_args()
    run("scripts.ingest_all", "--seasons", "6", "--skip-elo", *(["--lineups"] if args.lineups else []))
    run("scripts.build_features")
    run("scripts.train_evaluate", *([] if args.full else ["--predict-only"]), *(["--fast"] if args.fast else []))
    run("scripts.export_dashboard_db")
    print("\nDone. Reload the dashboard page (or press R) to see the new fixtures.")


if __name__ == "__main__":
    main()
