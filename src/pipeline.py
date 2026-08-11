"""
Build Plan step 7-9 (orchestration): runs the full pipeline end-to-end and
persists every artifact the Streamlit app and final report depend on.

Run with:  python3 src/pipeline.py
"""
import os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import os
import json
import sys
import pandas as pd
import joblib

sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from generate_data import generate_dataset
from features import engineer_features, build_model_matrix
import density_estimation
import clustering
import decision_tree
import svm_model

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
PLOT_DIR = os.path.join(PROJECT_ROOT, "plots")


def main():
    print("[1/7] Generating dataset...")
    df = generate_dataset()
    df.to_csv(f"{DATA_DIR}/mobile_usage.csv", index=False)

    print("[2/7] Engineering features...")
    df_eng = engineer_features(df)
    df_eng.to_csv(f"{DATA_DIR}/mobile_usage_engineered.csv", index=False)

    print("[3/7] CO5: density estimation (kNN + Nadaraya-Watson)...")
    density_report = density_estimation.run(df_eng)

    print("[4/7] CO5: clustering (k-means + hierarchical Ward)...")
    cluster_report, cluster_profiles = clustering.run(df_eng, k_override=5)
    df_clustered = pd.read_csv(f"{DATA_DIR}/mobile_usage_clustered.csv")
    feature_cols = joblib.load(f"{MODEL_DIR}/feature_cols.joblib")

    print("[5/7] CO6: decision tree (entropy + cost-complexity pruning)...")
    tree_report, _ = decision_tree.run(df_clustered, feature_cols)

    print("[6/7] CO6: SVM (soft margin, linear vs RBF)...")
    svm_report = svm_model.run(df_clustered, feature_cols)

    print("[7/7] Saving combined summary...")
    summary = {
        "density_estimation": density_report,
        "clustering": {k: v for k, v in cluster_report.items()},
        "decision_tree": {k: v for k, v in tree_report.items() if k != "classification_report_archetype"},
        "svm": {k: v for k, v in svm_report.items() if k != "classification_report_best"},
    }

    def default(o):
        try:
            return float(o)
        except Exception:
            return str(o)

    with open(f"{MODEL_DIR}/pipeline_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=default)

    with open(f"{MODEL_DIR}/decision_tree_classification_report.txt", "w") as f:
        f.write(tree_report["classification_report_archetype"])
    with open(f"{MODEL_DIR}/svm_classification_report.txt", "w") as f:
        f.write(svm_report["classification_report_best"])

    cluster_profiles.round(3).to_csv(f"{MODEL_DIR}/cluster_feature_profiles.csv")

    print("\nDone. Pipeline summary:")
    print(json.dumps(summary, indent=2, default=default))


if __name__ == "__main__":
    main()
