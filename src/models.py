from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from catboost import CatBoostClassifier

SEED = 42

NUM_COLS = ["ClientPeriod", "MonthlySpending", "TotalSpent"]
BIN_INT_COLS = ["IsSeniorCitizen"]
CAT_COLS = [
    "Sex", "HasPartner", "HasChild", "HasPhoneService",
    "HasMultiplePhoneNumbers", "HasInternetService",
    "HasOnlineSecurityService", "HasOnlineBackup", "HasDeviceProtection",
    "HasTechSupportAccess", "HasOnlineTV", "HasMovieSubscription",
    "HasContractPhone", "IsBillingPaperless", "PaymentMethod",
]

def _onehot():
    return OneHotEncoder(drop="if_binary", handle_unknown="ignore")

def preprocessor_scaled():
    """Для линейных моделей: scaling чисел + one-hot."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", _onehot(), CAT_COLS),
        ("bin", "passthrough", BIN_INT_COLS),
    ])

def preprocessor_unscaled():

    return ColumnTransformer([
        ("num", "passthrough", NUM_COLS),
        ("cat", _onehot(), CAT_COLS),
        ("bin", "passthrough", BIN_INT_COLS),
    ])

def build_baseline():
    return DummyClassifier(strategy="prior")

def build_logreg(C=1.0):
    return Pipeline([
        ("prep", preprocessor_scaled()),
        ("clf", LogisticRegression(C=C, max_iter=1000, random_state=SEED)),
    ])

def build_tree(max_depth=5, min_samples_leaf=20):
    return Pipeline([
        ("prep", preprocessor_unscaled()),
        ("clf", DecisionTreeClassifier(max_depth=max_depth,
                                       min_samples_leaf=min_samples_leaf,
                                       random_state=SEED)),
    ])

def build_forest(n_estimators=300, max_depth=None, min_samples_leaf=5):
    return Pipeline([
        ("prep", preprocessor_unscaled()),
        ("clf", RandomForestClassifier(n_estimators=n_estimators,
                                       max_depth=max_depth,
                                       min_samples_leaf=min_samples_leaf,
                                       random_state=SEED, n_jobs=1)),
    ])

def build_catboost(iterations=500, depth=6, learning_rate=0.05):
    return CatBoostClassifier(
        iterations=iterations, depth=depth, learning_rate=learning_rate,
        random_seed=SEED, verbose=0, thread_count=1,
    )

def get_fit_params():
    return {"catboost": {"cat_features": CAT_COLS}}

def get_models():
    return {
        "baseline": build_baseline(),
        "logreg": build_logreg(),
        "tree": build_tree(),
        "forest": build_forest(),
        "catboost": build_catboost(),
    }