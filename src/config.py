import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

TRAIN_DF = pd.read_csv(PROJECT_ROOT / "CHURN_DATA/train.csv")
TEST_DF = pd.read_csv(PROJECT_ROOT/ "CHURN_DATA/test.csv")

TARGET_COLUMN = "Churn"