"""
Feature engineering (Build Plan step 2).

- Cyclical encoding of peak_usage_hour (sin/cos) so midnight and 23:59 are
  treated as neighbors instead of maximally distant.
- One-hot encode categorical columns (gender, device_type).
- Assemble the numeric feature matrix used by every downstream model
  (density estimation, clustering, tree, SVM). true_archetype and
  binge_risk_score are kept OUT of the unsupervised feature matrix --
  true_archetype is validation-only ground truth, binge_risk_score is a
  supervised target, not an input.
"""
import os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import os
import numpy as np
import pandas as pd

CATEGORY_RATIO_COLS = [
    "social_media_ratio", "gaming_ratio", "productivity_ratio",
    "entertainment_ratio", "education_ratio", "communication_ratio",
    "shopping_ratio", "utilities_ratio",
]

USAGE_COLS = [
    "num_sessions_per_day", "avg_session_duration_min", "longest_session_min",
    "shortest_session_min", "total_screen_time_min", "num_unlocks",
    "num_notifications", "app_switch_count", "avg_session_gap_min",
    "num_apps_installed", "late_night_usage_min", "morning_usage_min",
    "weekend_weekday_ratio",
]

WELLBEING_COLS = [
    "digital_wellbeing_score", "self_control_rating", "stress_level",
    "sleep_duration_hrs", "screen_time_before_bed_min", "exercise_minutes",
    "user_satisfaction_score",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # cyclical time-of-day encoding: hour in [0, 24) -> point on the unit circle
    radians = 2 * np.pi * df["peak_usage_hour"] / 24.0
    df["peak_hour_sin"] = np.sin(radians)
    df["peak_hour_cos"] = np.cos(radians)

    # one-hot encode low-cardinality categoricals
    df = pd.get_dummies(df, columns=["gender", "device_type"], prefix=["gender", "device"])

    return df


def build_model_matrix(df_eng: pd.DataFrame):
    """Returns (X_df, feature_names) — the numeric matrix fed to unsupervised
    models (density estimation + clustering). Age is included as a mild
    demographic signal; identifiers/labels/targets are excluded."""
    dummy_cols = [c for c in df_eng.columns if c.startswith("gender_") or c.startswith("device_")]
    feature_cols = (
        ["age"] + USAGE_COLS + CATEGORY_RATIO_COLS + WELLBEING_COLS +
        ["peak_hour_sin", "peak_hour_cos"] + dummy_cols
    )
    X = df_eng[feature_cols].astype(float)
    return X, feature_cols


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(PROJECT_ROOT, "data/mobile_usage.csv"))
    df_eng = engineer_features(df)
    X, cols = build_model_matrix(df_eng)
    print("Engineered shape:", df_eng.shape)
    print("Model matrix shape:", X.shape, "| # features:", len(cols))
    print(cols)
    df_eng.to_csv(os.path.join(PROJECT_ROOT, "data/mobile_usage_engineered.csv"), index=False)
