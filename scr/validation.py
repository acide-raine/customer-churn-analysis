import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_score, recall_score, f1_score


CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision"}

def evaluate(model, X, y, fit_params=None):
    res = cross_validate(
        model, X, y,
        cv=CV, scoring=SCORING,
        return_train_score=True,
        n_jobs=-1,
        error_score="raise",
        params=fit_params,
    )
    row = {}
    for name in SCORING:
        val, train = res[f"test_{name}"], res[f"train_{name}"]
        row[f"{name}_val"] = val.mean().round(4)
        row[f"{name}_std"] = val.std().round(4)
        row[f"{name}_train"] = train.mean().round(4)
    return row

def run_experiments(models: dict, X, y, fit_params=None) -> pd.DataFrame:
    fit_params = fit_params or {}
    rows = {
        name: evaluate(model, X, y, fit_params.get(name))
        for name, model in models.items()
    }
    return pd.DataFrame(rows).T.sort_values("roc_auc_val", ascending=False)

def predict_proba(model, X_train, y_train, X_new):
    model.fit(X_train, y_train)
    return model.predict_proba(X_new)[:, 1]

def oof_proba(model, X, y, fit_params=None):
    proba = cross_val_predict(
        model, X, y, cv=CV, method="predict_proba",
        params=fit_params, n_jobs=-1,
    )
    return proba[:, 1]

def metrics_at(y, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
    }

def run_search(search, X, y, fit_params=None):
    search.fit(X, y, **(fit_params or {}))
    res = pd.DataFrame(search.cv_results_)
    params = [c for c in res.columns if c.startswith("param_")]
    cols = params + ["mean_train_roc_auc", "mean_test_roc_auc",
                     "std_test_roc_auc", "mean_test_pr_auc"]
    return search, res[cols].sort_values("mean_test_roc_auc", ascending=False).round(4)

def threshold_table(y, proba, thresholds=np.arange(0.1, 0.71, 0.1)):
    return pd.DataFrame(
        {round(t, 2): metrics_at(y, proba, t) for t in thresholds}
    ).T.round(3)