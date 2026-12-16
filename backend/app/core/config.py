import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "heartguard.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)

APP_TITLE = "HeartGuard 2.0 API"
APP_DESCRIPTION = "AI-Powered Cardiovascular Clinical Decision Support Platform Backend API"
APP_VERSION = "2.0.0"

UCI_DATASET_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
