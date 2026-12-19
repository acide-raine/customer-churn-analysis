import pandas as pd
from sklearn.model_selection import train_test_split
from src import config

def clean_total_spent(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TotalSpent"] = pd.to_numeric(df["TotalSpent"], errors="coerce")

    new_clients = df["ClientPeriod"] == 0
    df.loc[new_clients, "TotalSpent"] = 0.0

    assert df["TotalSpent"].notna().all(), "NaN вне ClientPeriod == 0"
    return df

def make_split(df, target, test_size=0.2, seed=42):
    X = df.drop(columns=target)
    y = df[target]
    return train_test_split(X, y, test_size=test_size,
                            stratify=y, random_state=seed)

def prepare_data():

    train_clean = clean_total_spent(config.TRAIN_DF)
    test_clean = clean_total_spent(config.TEST_DF)

    X_train, X_hold, y_train, y_hold = make_split(train_clean, config.TARGET_COLUMN)

    return X_train, X_hold, y_train, y_hold, test_clean