"""
CO6 — Soft-margin SVM classifier (Build Plan step 6).

- Soft-margin SVM (parameter C controls the margin/misclassification trade-off)
- Kernel comparison: linear vs RBF
- Report: number of support vectors, effective margin width (for the linear
  kernel, margin = 2 / ||w||), and F1 score
- Predicts archetype from the same standardized feature matrix used by
  clustering, so the whole pipeline shares one preprocessing path.
"""
import os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler
import joblib


def run(df_clustered: pd.DataFrame, feature_cols: list,
        out_dir=os.path.join(PROJECT_ROOT, "plots"), model_dir=os.path.join(PROJECT_ROOT, "models")):

    X = df_clustered[feature_cols].astype(float)
    y = df_clustered["archetype"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    results = {}

    # ---- Linear kernel, soft margin, small grid search over C ----
    lin_grid = GridSearchCV(
        SVC(kernel="linear"), param_grid={"C": [0.1, 1, 5, 10]}, cv=3, n_jobs=-1
    )
    lin_grid.fit(X_train_s, y_train)
    svm_linear = lin_grid.best_estimator_
    pred_lin = svm_linear.predict(X_test_s)
    acc_lin = accuracy_score(y_test, pred_lin)
    f1_lin = f1_score(y_test, pred_lin, average="macro")
    n_sv_lin = svm_linear.support_vectors_.shape[0]
    # margin width per one-vs-one hyperplane: 2 / ||w|| (averaged over the OVO planes)
    margins = [2.0 / np.linalg.norm(w) for w in svm_linear.coef_]
    avg_margin_lin = float(np.mean(margins))

    results["linear"] = dict(
        best_C=lin_grid.best_params_["C"], accuracy=acc_lin, f1_macro=f1_lin,
        n_support_vectors=int(n_sv_lin), avg_margin_width=avg_margin_lin,
    )

    # ---- RBF kernel, soft margin, small grid search over C and gamma ----
    rbf_grid = GridSearchCV(
        SVC(kernel="rbf"),
        param_grid={"C": [1, 5, 10, 20], "gamma": ["scale", 0.01, 0.1]},
        cv=3, n_jobs=-1,
    )
    rbf_grid.fit(X_train_s, y_train)
    svm_rbf = rbf_grid.best_estimator_
    pred_rbf = svm_rbf.predict(X_test_s)
    acc_rbf = accuracy_score(y_test, pred_rbf)
    f1_rbf = f1_score(y_test, pred_rbf, average="macro")
    n_sv_rbf = svm_rbf.support_vectors_.shape[0]

    results["rbf"] = dict(
        best_C=rbf_grid.best_params_["C"], best_gamma=rbf_grid.best_params_["gamma"],
        accuracy=acc_rbf, f1_macro=f1_rbf, n_support_vectors=int(n_sv_rbf),
    )

    # ---- comparison plot ----
    fig, ax = plt.subplots(figsize=(6, 4.5))
    labels = ["Linear", "RBF"]
    accs = [acc_lin, acc_rbf]
    f1s = [f1_lin, f1_rbf]
    x = np.arange(2)
    width = 0.35
    ax.bar(x - width / 2, accs, width, label="Accuracy", color="#4C72B0")
    ax.bar(x + width / 2, f1s, width, label="F1 (macro)", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_title("SVM Kernel Comparison: Linear vs. RBF")
    ax.legend()
    for i, (a, f) in enumerate(zip(accs, f1s)):
        ax.text(i - width / 2, a + 0.01, f"{a:.3f}", ha="center", fontsize=8)
        ax.text(i + width / 2, f + 0.01, f"{f:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/svm_kernel_comparison.png", dpi=150)
    plt.close(fig)

    # save the better-performing model as the deployed SVM.
    # On a tie (common here since archetypes are highly separable), prefer the
    # linear kernel: same accuracy, fewer support vectors, and an interpretable
    # margin -- Occam's razor over the more complex RBF kernel.
    if acc_rbf > acc_lin + 1e-6:
        best_model, best_name = svm_rbf, "rbf"
    else:
        best_model, best_name = svm_linear, "linear"
    joblib.dump(best_model, f"{model_dir}/svm_best.joblib")
    joblib.dump(scaler, f"{model_dir}/svm_scaler.joblib")
    joblib.dump(best_name, f"{model_dir}/svm_best_kernel.joblib")

    results["deployed_kernel"] = best_name
    results["classification_report_best"] = classification_report(
        y_test, best_model.predict(X_test_s)
    )
    return results


if __name__ == "__main__":
    import joblib as jl
    df = pd.read_csv(os.path.join(PROJECT_ROOT, "data/mobile_usage_clustered.csv"))
    feature_cols = jl.load(os.path.join(PROJECT_ROOT, "models/feature_cols.joblib"))
    results = run(df, feature_cols)
    import pprint
    pprint.pprint({k: v for k, v in results.items() if k != "classification_report_best"})
    print(results["classification_report_best"])
