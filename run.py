"""Single entry point: python run.py <stage> [--force]."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

STAGES = ["data", "features", "test", "identify", "forecast", "robustness", "report", "all"]


def run_stage(stage: str, force: bool) -> None:
    from src.data import load_config

    cfg = load_config()
    if stage == "data":
        from src import data
        data.run(cfg, force)
    elif stage == "features":
        from src import features
        features.run(cfg, force)
    elif stage == "test":
        code = subprocess.call([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], cwd=ROOT)
        if code:
            raise SystemExit(code)
    elif stage == "identify":
        from src import identification
        identification.run(cfg, force)
    elif stage == "forecast":
        from src import forecasting
        forecasting.run(cfg, force)
    elif stage == "robustness":
        from src import robustness
        robustness.run(cfg, force)
    elif stage == "report":
        from src import reporting
        reporting.run(cfg, force)


def main() -> None:
    p = argparse.ArgumentParser(description="Detecting Hidden Financial Market Regimes: NIFTY 50 study.")
    p.add_argument("stage", choices=STAGES, help="stage to run: " + ", ".join(STAGES))
    p.add_argument("--force", action="store_true", help="recompute even if saved output exists")
    a = p.parse_args()
    stages = STAGES[:-1] if a.stage == "all" else [a.stage]
    for s in stages:
        print(f"=== {s} ===", flush=True)
        run_stage(s, a.force)


if __name__ == "__main__":
    main()
