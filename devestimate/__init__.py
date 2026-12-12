"""Shared paths for the DevEstimate app and training commands."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "text_model.joblib"
RESULTS_DIR = ROOT / "results"
