from sklearn.metrics import roc_auc_score, average_precision_score, classification_report

from src.preprocess import prepare_data
from src.models import get_models, get_fit_params


def evaluate_holdout(model, X_train, y_train, X_hold, y_hold, fit_params=None):
    if fit_params:
        model.fit(X_train, y_train, **fit_params)
    else:
        model.fit(X_train, y_train)
    
    proba = model.predict_proba(X_hold)[:, 1]
    
    roc_auc = roc_auc_score(y_hold, proba)
    pr_auc = average_precision_score(y_hold, proba)
    
    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "proba": proba,
    }


def main():
    X_train, X_hold, y_train, y_hold, _ = prepare_data()
    
    models = get_models()
    fit_params = get_fit_params()
    
    selected_models = {
        "catboost": models["catboost"],
        "logreg": models["logreg"],
    }
    
    results = {}
    for name, model in selected_models.items():
        fp = fit_params.get(name)
        res = evaluate_holdout(model, X_train, y_train, X_hold, y_hold, fp)
        results[name] = res
        print(f"{name}: ROC-AUC={res['roc_auc']:.4f}, PR-AUC={res['pr_auc']:.4f}")
    
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    print(f"\nBest model: {best_name}")
    print(classification_report(y_hold, (results[best_name]["proba"] >= 0.5).astype(int)))


if __name__ == "__main__":
    main()