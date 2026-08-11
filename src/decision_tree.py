"""
CO6 — Decision tree classifier (Build Plan step 5).

- Multivariate decision tree, entropy / information-gain splits
- Cost-complexity pruning (ccp_alpha path), before/after comparison
- Rule extraction via sklearn.tree.export_text
- Predicts BOTH the discovered archetype (classification) and a binned
  binge-risk level (classification) from early usage signals.
"""
import os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
import joblib


def bin_binge_risk(score):
    if score < 33:
        return "Low"
    elif score < 66:
        return "Moderate"
    return "High"


def run(df_clustered: pd.DataFrame, feature_cols: list,
        out_dir=os.path.join(PROJECT_ROOT, "plots"), model_dir=os.path.join(PROJECT_ROOT, "models")):

    X = df_clustered[feature_cols].astype(float)
    y_archetype = df_clustered["archetype"]
    df_clustered = df_clustered.copy()
    df_clustered["binge_risk_level"] = df_clustered["binge_risk_score"].apply(bin_binge_risk)
    y_risk = df_clustered["binge_risk_level"]

    X_train, X_test, y_train, y_test, yr_train, yr_test = train_test_split(
        X, y_archetype, y_risk, test_size=0.2, random_state=42, stratify=y_archetype
    )

    # ---- baseline (unpruned) tree, entropy criterion ----
    tree_full = DecisionTreeClassifier(criterion="entropy", random_state=42)
    tree_full.fit(X_train, y_train)
    acc_full = accuracy_score(y_test, tree_full.predict(X_test))
    f1_full = f1_score(y_test, tree_full.predict(X_test), average="macro")

    # ---- cost-complexity pruning path ----
    path = tree_full.cost_complexity_pruning_path(X_train, y_train)
    ccp_alphas = path.ccp_alphas[:-1]  # drop the trivial single-node alpha
    # subsample alphas for tractability if there are many
    if len(ccp_alphas) > 40:
        ccp_alphas = ccp_alphas[np.linspace(0, len(ccp_alphas) - 1, 40).astype(int)]

    alpha_accs = []
    trees = []
    for alpha in ccp_alphas:
        t = DecisionTreeClassifier(criterion="entropy", random_state=42, ccp_alpha=alpha)
        t.fit(X_train, y_train)
        alpha_accs.append(accuracy_score(y_test, t.predict(X_test)))
        trees.append(t)

    best_idx = int(np.argmax(alpha_accs))
    best_alpha = ccp_alphas[best_idx]
    tree_pruned = trees[best_idx]
    acc_pruned = alpha_accs[best_idx]
    f1_pruned = f1_score(y_test, tree_pruned.predict(X_test), average="macro")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ccp_alphas, alpha_accs, marker="o", ms=3, color="#4C72B0")
    ax.axvline(best_alpha, color="#C44E52", ls="--", label=f"chosen alpha={best_alpha:.5f}")
    ax.set_xlabel("ccp_alpha (cost-complexity pruning strength)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Cost-Complexity Pruning: Accuracy vs. Alpha")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{out_dir}/decision_tree_pruning_path.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(16, 9))
    plot_tree(tree_pruned, feature_names=feature_cols, class_names=tree_pruned.classes_,
              filled=True, max_depth=3, fontsize=8, ax=ax)
    ax.set_title(f"Pruned Decision Tree (depth capped at 3 for display), alpha={best_alpha:.5f}")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/decision_tree_pruned_viz.png", dpi=150)
    plt.close(fig)

    rules_text = export_text(tree_pruned, feature_names=feature_cols, max_depth=4)
    with open(f"{model_dir}/decision_tree_rules.txt", "w") as f:
        f.write(f"PRUNED DECISION TREE RULES (alpha={best_alpha:.6f})\n")
        f.write("=" * 70 + "\n")
        f.write(rules_text)

    # ---- second tree: predict binge-risk LEVEL (with pruning too) ----
    risk_tree_full = DecisionTreeClassifier(criterion="entropy", random_state=42)
    risk_tree_full.fit(X_train, yr_train)
    risk_path = risk_tree_full.cost_complexity_pruning_path(X_train, yr_train)
    r_alphas = risk_path.ccp_alphas[:-1]
    if len(r_alphas) > 40:
        r_alphas = r_alphas[np.linspace(0, len(r_alphas) - 1, 40).astype(int)]
    r_accs, r_trees = [], []
    for alpha in r_alphas:
        t = DecisionTreeClassifier(criterion="entropy", random_state=42, ccp_alpha=alpha)
        t.fit(X_train, yr_train)
        r_accs.append(accuracy_score(yr_test, t.predict(X_test)))
        r_trees.append(t)
    r_best_idx = int(np.argmax(r_accs))
    risk_tree_pruned = r_trees[r_best_idx]
    risk_acc = r_accs[r_best_idx]

    joblib.dump(tree_pruned, f"{model_dir}/decision_tree_archetype.joblib")
    joblib.dump(risk_tree_pruned, f"{model_dir}/decision_tree_binge_risk.joblib")

    report = {
        "unpruned_test_accuracy": acc_full,
        "unpruned_test_f1_macro": f1_full,
        "unpruned_depth": tree_full.get_depth(),
        "unpruned_n_leaves": tree_full.get_n_leaves(),
        "pruned_test_accuracy": acc_pruned,
        "pruned_test_f1_macro": f1_pruned,
        "pruned_depth": tree_pruned.get_depth(),
        "pruned_n_leaves": tree_pruned.get_n_leaves(),
        "chosen_ccp_alpha": float(best_alpha),
        "binge_risk_tree_accuracy": risk_acc,
        "classification_report_archetype": classification_report(y_test, tree_pruned.predict(X_test)),
    }
    return report, (X_test, y_test, yr_test)


if __name__ == "__main__":
    import joblib as jl
    df = pd.read_csv(os.path.join(PROJECT_ROOT, "data/mobile_usage_clustered.csv"))
    feature_cols = jl.load(os.path.join(PROJECT_ROOT, "models/feature_cols.joblib"))
    report, _ = run(df, feature_cols)
    import pprint
    pprint.pprint({k: v for k, v in report.items() if k != "classification_report_archetype"})
    print(report["classification_report_archetype"])
