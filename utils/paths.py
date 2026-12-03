from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PHASE3_DIR = DATA_DIR / "phase3"
PHASE5_DIR = DATA_DIR / "phase5"
PHASE6_DIR = DATA_DIR / "phase6"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
DATASET_PATH = PHASE3_DIR / "shots.parquet"
PHASE5_SUMMARY_PATH = PHASE5_DIR / "phase5_summary.json"
TEST_PREDICTIONS_PATH = PHASE5_DIR / "test_predictions.parquet"
