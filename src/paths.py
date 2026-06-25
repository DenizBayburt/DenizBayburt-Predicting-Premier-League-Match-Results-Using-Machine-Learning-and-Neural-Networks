from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
FEATURE_SELECTION_DIR = OUTPUTS_DIR / "feature_selection"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"


def ensure_pipeline_dirs():
    for directory in (
        PROCESSED_DATA_DIR,
        OUTPUTS_DIR,
        FEATURE_SELECTION_DIR,
        FIGURES_DIR,
        METRICS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
