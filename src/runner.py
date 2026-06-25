import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_selection import main as run_feature_selection
from src.models.logistic_regression import main as run_logistic
from src.models.mlp import main as run_mlp
from src.models.xgboost_model import main as run_xgboost
from src.paths import ensure_pipeline_dirs
from src.read_data import PremierLeagueDataProcessor


PIPELINE_STEPS = ("data", "feature-selection", "logistic", "xgboost", "mlp")


def run_data_preparation():
    PremierLeagueDataProcessor(start=True)


def main():
    ensure_pipeline_dirs()

    parser = argparse.ArgumentParser(description="Run EPL match outcome prediction pipeline.")
    parser.add_argument(
        "steps",
        nargs="*",
        choices=PIPELINE_STEPS + ("all",),
        default=["all"],
        help="Pipeline step(s) to run. Defaults to all.",
    )
    args = parser.parse_args()

    steps = list(PIPELINE_STEPS) if "all" in args.steps else args.steps

    for step in steps:
        print(f"\n=== Running {step} ===")
        if step == "data":
            run_data_preparation()
        elif step == "feature-selection":
            run_feature_selection()
        elif step == "logistic":
            run_logistic()
        elif step == "xgboost":
            run_xgboost()
        elif step == "mlp":
            run_mlp()


if __name__ == "__main__":
    main()
