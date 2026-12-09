# scr/reporting.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def best_row(search):
    r, i = search.cv_results_, search.best_index_
    return {
        "roc_auc_val": r["mean_test_roc_auc"][i],
        "roc_auc_std": r["std_test_roc_auc"][i],
        "pr_auc_val": r["mean_test_pr_auc"][i],
        "roc_auc_train": r["mean_train_roc_auc"][i],
    }

def compare_before_after(results, tuned: dict):
    cols = ["roc_auc_val", "roc_auc_std", "pr_auc_val", "roc_auc_train"]
    before = results[cols].astype(float).add_suffix("_before")
    after = pd.DataFrame({name: best_row(s) for name, s in tuned.items()}).T
    after = after[cols].astype(float).add_suffix("_after")

    table = before.join(after)
    table["roc_auc_delta"] = table["roc_auc_val_after"] - table["roc_auc_val_before"]
    return table.sort_values("roc_auc_val_before", ascending=False).round(4)

def plot_before_after(table):
    models = table.index.tolist()
    x = np.arange(len(models))
    w = 0.38

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w/2, table["roc_auc_val_before"], w,
           yerr=table["roc_auc_std_before"], capsize=4, label="до подбора")
    ax.bar(x + w/2, table["roc_auc_val_after"], w,
           yerr=table["roc_auc_std_after"], capsize=4, label="после подбора")

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0.78, 0.87)
    ax.set_ylabel("ROC-AUC (CV val)")
    ax.set_title("ROC-AUC до и после подбора гиперпараметров (усы = std по фолдам)")
    ax.legend()
    plt.tight_layout()
    plt.show()