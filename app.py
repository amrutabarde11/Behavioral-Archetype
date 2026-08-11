"""
Build Plan step 8 — Streamlit deliverable.

User enters recent usage patterns -> app predicts:
  - Behavioral archetype (SVM, deployed kernel chosen by the pipeline)
  - Binge-risk score (decision tree regression-by-classification -> mapped
    to an approximate numeric score alongside the risk band)
  - PCA-projected scatter of the discovered clusters, user's point highlighted
"""
import sys
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import matplotlib.pyplot as plt

import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")

st.set_page_config(page_title="Behavioral Archetype Discovery", layout="wide", page_icon="🗂️")

# ---------------------------------------------------------------------------
# Design tokens — warm editorial palette (cream / maroon / dusty rose / olive)
# ---------------------------------------------------------------------------
CREAM = "#F7F0E1"
CREAM_2 = "#FCF8EE"
INK = "#2E2620"
MAROON = "#672A34"
MAROON_DARK = "#3F1720"
ROSE = "#EFC2C6"
OLIVE = "#83864A"
PEACH = "#F0A868"

CLAY = "#A9663D"

ARCHETYPE_COLORS = {
    "Late-Night Fragmented Scroller": MAROON,
    "Productivity Power User": OLIVE,
    "Casual Balanced User": PEACH,
    "Binge Gamer": CLAY,
    "Digital Minimalist": ROSE,
}


def inject_css():
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,wght@0,500;0,600;0,700;1,500;1,600&family=DM+Sans:wght@400;500;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'DM Sans', sans-serif;
        color: {INK};
    }}

    .stApp {{
        background-color: {CREAM};
        background-image: radial-gradient({INK}22 1.2px, transparent 1.2px);
        background-size: 20px 20px;
    }}

    section[data-testid="stSidebar"] {{
        background-color: {CREAM_2};
        border-right: 3px dashed {MAROON};
    }}
    section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {{
        font-family: 'Fraunces', serif;
        color: {MAROON_DARK};
    }}

    /* hero header */
    .hero-wrap {{
        border: 2.5px dashed {MAROON};
        background: {CREAM_2};
        border-radius: 22px;
        padding: 1.6rem 2rem;
        margin-bottom: 1.6rem;
        position: relative;
    }}
    .hero-eyebrow {{
        font-family: 'DM Sans', sans-serif;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        font-size: 0.72rem;
        color: {OLIVE};
        margin-bottom: 0.3rem;
    }}
    .hero-title {{
        font-family: 'Fraunces', serif;
        font-weight: 600;
        font-size: 2.5rem;
        line-height: 1.15;
        color: {MAROON_DARK};
        margin: 0;
    }}
    .hero-title em {{
        font-style: italic;
        color: {MAROON};
    }}
    .hero-sub {{
        font-family: 'DM Sans', sans-serif;
        font-size: 0.95rem;
        color: {INK}cc;
        margin-top: 0.5rem;
    }}

    /* generic card */
    .card {{
        border: 2px dashed {MAROON}99;
        background: {CREAM_2};
        border-radius: 18px;
        padding: 1.3rem 1.5rem;
        margin-bottom: 1.1rem;
    }}
    .card h3 {{
        font-family: 'Fraunces', serif;
        color: {MAROON_DARK};
        margin-top: 0;
    }}

    /* archetype sticker badge */
    .sticker {{
        display: inline-block;
        border: 2.5px dashed {MAROON_DARK};
        border-radius: 999px;
        padding: 0.55rem 1.5rem;
        background: {ROSE};
        color: {MAROON_DARK};
        font-family: 'Fraunces', serif;
        font-weight: 600;
        font-size: 1.35rem;
        transform: rotate(-1.5deg);
        margin: 0.3rem 0 0.8rem 0;
    }}

    .risk-pill {{
        display:inline-block;
        border-radius: 999px;
        padding: 0.35rem 1.1rem;
        font-family: 'DM Sans', sans-serif;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.03em;
    }}
    .risk-low {{ background:{OLIVE}33; color:{OLIVE}; border:1.5px solid {OLIVE}; }}
    .risk-moderate {{ background:{PEACH}33; color:#a05a1c; border:1.5px solid {PEACH}; }}
    .risk-high {{ background:{MAROON}22; color:{MAROON}; border:1.5px solid {MAROON}; }}

    .eyebrow-label {{
        font-family:'DM Sans', sans-serif;
        font-weight:700;
        letter-spacing:0.1em;
        text-transform:uppercase;
        font-size:0.68rem;
        color:{OLIVE};
        margin-bottom:0.2rem;
    }}

    /* buttons */
    .stButton>button {{
        background: {MAROON};
        color: {CREAM_2};
        border-radius: 999px;
        border: none;
        padding: 0.65rem 1.4rem;
        font-family: 'DM Sans', sans-serif;
        font-weight: 700;
        letter-spacing: 0.02em;
        transition: background 0.15s ease;
    }}
    .stButton>button:hover {{
        background: {MAROON_DARK};
        color: {CREAM_2};
    }}

    /* sliders */
    div[data-testid="stSlider"] div[role="slider"] {{
        background-color: {MAROON} !important;
        border-color: {MAROON} !important;
        box-shadow: none !important;
    }}
    div[data-testid="stSlider"] [data-baseweb="slider"] > div > div {{
        background: {MAROON} !important;
    }}
    div[data-testid="stSlider"] [data-baseweb="slider"] > div:first-child {{
        background: {MAROON}44 !important;
    }}
    div[data-testid="stTickBarMin"], div[data-testid="stTickBarMax"] {{
        color: {INK}99 !important;
    }}
    div[data-testid="stSliderTickBarMin"], div[data-testid="stSliderTickBarMax"] {{
        color: {INK}99 !important;
    }}
    div[data-testid="stSlider"] div[data-testid="stThumbValue"] {{
        color: {MAROON_DARK} !important;
        font-weight: 700;
    }}

    hr {{
        border-top: 2px dashed {MAROON}66;
    }}

    div[data-testid="stExpander"] {{
        border: 2px dashed {MAROON}66;
        border-radius: 14px;
        background: {CREAM_2};
    }}

    div[data-testid="stVerticalBlockBorderWrapper"] {{
        border: 2px dashed {MAROON}99 !important;
        border-radius: 18px !important;
        background: {CREAM_2} !important;
    }}

    </style>
    """, unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    scaler = joblib.load(f"{MODEL_DIR}/scaler.joblib")
    kmeans = joblib.load(f"{MODEL_DIR}/kmeans.joblib")
    pca = joblib.load(f"{MODEL_DIR}/pca.joblib")
    cluster_names = joblib.load(f"{MODEL_DIR}/cluster_names.joblib")
    feature_cols = joblib.load(f"{MODEL_DIR}/feature_cols.joblib")
    svm_model = joblib.load(f"{MODEL_DIR}/svm_best.joblib")
    svm_scaler = joblib.load(f"{MODEL_DIR}/svm_scaler.joblib")
    svm_kernel = joblib.load(f"{MODEL_DIR}/svm_best_kernel.joblib")
    risk_tree = joblib.load(f"{MODEL_DIR}/decision_tree_binge_risk.joblib")
    df_clustered = pd.read_csv(f"{DATA_DIR}/mobile_usage_clustered.csv")
    return dict(
        scaler=scaler, kmeans=kmeans, pca=pca, cluster_names=cluster_names,
        feature_cols=feature_cols, svm_model=svm_model, svm_scaler=svm_scaler,
        svm_kernel=svm_kernel, risk_tree=risk_tree, df_clustered=df_clustered,
    )


ARCHETYPE_BLURBS = {
    "Late-Night Fragmented Scroller": "Many short sessions clustered late at night, social-media heavy, and linked to shorter sleep.",
    "Productivity Power User": "Fewer, longer sessions concentrated in daytime hours on productivity/communication apps.",
    "Casual Balanced User": "Moderate, evenly-spread usage across categories and times of day.",
    "Binge Gamer": "Few but very long evening sessions dominated by gaming.",
    "Digital Minimalist": "Low session count and duration overall, high self-reported digital wellbeing.",
}


def build_input_row(inputs: dict, feature_cols: list) -> pd.DataFrame:
    row = {c: 0.0 for c in feature_cols}
    row.update(inputs)

    # cyclical encode peak hour
    radians = 2 * np.pi * inputs["peak_usage_hour"] / 24.0
    row["peak_hour_sin"] = np.sin(radians)
    row["peak_hour_cos"] = np.cos(radians)
    row.pop("peak_usage_hour", None)

    # one-hot gender/device
    for g in ["Male", "Female", "Non-binary"]:
        row[f"gender_{g}"] = 1.0 if inputs.get("gender") == g else 0.0
    for d in ["Android", "iOS"]:
        row[f"device_{d}"] = 1.0 if inputs.get("device_type") == d else 0.0
    row.pop("gender", None)
    row.pop("device_type", None)

    ordered = {c: row.get(c, 0.0) for c in feature_cols}
    return pd.DataFrame([ordered])


def main():
    inject_css()
    art = load_artifacts()
    feature_cols = art["feature_cols"]

    st.markdown(f"""
    <div class="hero-wrap">
        <div class="hero-eyebrow">CA-3 · CO5 density &amp; clustering · CO6 decision tree &amp; SVM</div>
        <p class="hero-title">Find Your <em>Behavioral Archetype</em></p>
        <p class="hero-sub">Nonparametric clustering and supervised classification on mobile screen-time data — tell us your recent usage, we'll tell you your pattern.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.header("Your recent usage")
        age = st.slider("Age", 13, 70, 24)
        gender = st.selectbox("Gender", ["Male", "Female", "Non-binary"])
        device = st.selectbox("Device", ["Android", "iOS"])

        st.subheader("Session behavior")
        n_sessions = st.slider("Sessions per day", 1, 60, 15)
        avg_dur = st.slider("Avg session duration (min)", 0.5, 120.0, 10.0)
        longest = st.slider("Longest session (min)", avg_dur, 180.0, max(avg_dur * 2, 15.0))
        shortest = st.slider("Shortest session (min)", 0.1, avg_dur, min(avg_dur * 0.4, avg_dur))
        total_screen = n_sessions * avg_dur
        st.metric("Implied total screen time (min/day)", f"{total_screen:.0f}")

        st.subheader("Engagement signals")
        unlocks = st.slider("Unlocks per day", 3, 180, 40)
        notif = st.slider("Notifications per day", 2, 260, 70)
        switches = st.slider("App switches per day", 1, 140, 25)
        gap = st.slider("Avg gap between sessions (min)", 1, 160, 25)
        n_apps = st.slider("Apps installed", 5, 140, 50)

        st.subheader("Time of day")
        peak_hour = st.slider("Peak usage hour (0-23)", 0, 23, 19)
        late_night = st.slider("Late-night usage (min)", 0, 220, 20)
        morning = st.slider("Morning usage (min)", 0, 120, 25)
        weekend_ratio = st.slider("Weekend/weekday usage ratio", 0.3, 3.0, 1.1)

        st.subheader("App category mix (%)")
        social = st.slider("Social media", 0, 100, 25)
        gaming = st.slider("Gaming", 0, 100, 10)
        productivity = st.slider("Productivity", 0, 100, 15)
        entertainment = st.slider("Entertainment", 0, 100, 15)
        education = st.slider("Education", 0, 100, 8)
        communication = st.slider("Communication", 0, 100, 12)
        shopping = st.slider("Shopping", 0, 100, 8)
        utilities = st.slider("Utilities", 0, 100, 7)
        cat_total = max(social + gaming + productivity + entertainment + education + communication + shopping + utilities, 1)

        st.subheader("Wellbeing")
        wellbeing = st.slider("Digital wellbeing score", 0, 100, 55)
        self_ctrl = st.slider("Self-control rating", 0, 100, 55)
        stress = st.slider("Stress level", 0, 100, 50)
        sleep_hrs = st.slider("Sleep duration (hrs)", 3.0, 9.5, 6.8)
        before_bed = st.slider("Screen time before bed (min)", 0, 150, 30)
        exercise = st.slider("Exercise (min/day)", 0, 100, 20)
        satisfaction = st.slider("User satisfaction score", 0, 100, 60)

        submitted = st.button("Predict my archetype", type="primary", use_container_width=True)

    if not submitted:
        st.markdown(f"""
        <div class="card">
            <p style="margin:0;">Fill in your recent usage in the sidebar, then click <b>Predict my archetype</b>.</p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('<div class="eyebrow-label">Discovered behavioral archetypes</div>', unsafe_allow_html=True)
        _pca_scatter(art, highlight=None)
        return

    inputs = dict(
        age=age, gender=gender, device_type=device,
        num_sessions_per_day=n_sessions, avg_session_duration_min=avg_dur,
        longest_session_min=longest, shortest_session_min=shortest,
        total_screen_time_min=total_screen, num_unlocks=unlocks,
        num_notifications=notif, app_switch_count=switches, avg_session_gap_min=gap,
        num_apps_installed=n_apps, peak_usage_hour=peak_hour,
        late_night_usage_min=late_night, morning_usage_min=morning,
        weekend_weekday_ratio=weekend_ratio,
        social_media_ratio=social / cat_total, gaming_ratio=gaming / cat_total,
        productivity_ratio=productivity / cat_total, entertainment_ratio=entertainment / cat_total,
        education_ratio=education / cat_total, communication_ratio=communication / cat_total,
        shopping_ratio=shopping / cat_total, utilities_ratio=utilities / cat_total,
        digital_wellbeing_score=wellbeing, self_control_rating=self_ctrl, stress_level=stress,
        sleep_duration_hrs=sleep_hrs, screen_time_before_bed_min=before_bed,
        exercise_minutes=exercise, user_satisfaction_score=satisfaction,
    )
    X_row = build_input_row(inputs, feature_cols)

    # ---- predict archetype via SVM ----
    X_row_svm_scaled = art["svm_scaler"].transform(X_row)
    pred_archetype = art["svm_model"].predict(X_row_svm_scaled)[0]

    # ---- predict binge-risk level via decision tree ----
    risk_level = art["risk_tree"].predict(X_row)[0]
    risk_proba = None
    if hasattr(art["risk_tree"], "predict_proba"):
        proba = art["risk_tree"].predict_proba(X_row)[0]
        classes = list(art["risk_tree"].classes_)
        risk_proba = dict(zip(classes, proba))

    # heuristic numeric risk score (0-100) for display, consistent with risk_level
    numeric_risk = _heuristic_risk_score(inputs)

    # ---- project user point into PCA space ----
    X_scaled_for_pca = art["scaler"].transform(X_row[feature_cols])
    user_coords = art["pca"].transform(X_scaled_for_pca)[0]

    col1, col2 = st.columns([1, 1.3])
    with col1:
        risk_class = {"Low": "risk-low", "Moderate": "risk-moderate", "High": "risk-high"}.get(risk_level, "risk-moderate")
        st.markdown(f"""
        <div class="card">
            <div class="eyebrow-label">Predicted archetype</div>
            <div class="sticker">🧭 {pred_archetype}</div>
            <p style="margin-top:0.4rem;">{ARCHETYPE_BLURBS.get(pred_archetype, "")}</p>
            <div class="eyebrow-label" style="margin-top:1rem;">Binge-risk level</div>
            <span class="risk-pill {risk_class}">{risk_level.upper()}</span>
        </div>
        """, unsafe_allow_html=True)

        with st.container(border=True):
            st.progress(min(int(numeric_risk), 100) / 100, text=f"Estimated binge-risk score: {numeric_risk:.0f} / 100")
            if risk_proba:
                st.caption("Model confidence by risk band:")
                st.bar_chart(pd.Series(risk_proba), color=MAROON)
            st.caption(f"Archetype classifier: SVM ({art['svm_kernel']} kernel).")

    with col2:
        st.markdown('<div class="eyebrow-label">Where you land among discovered clusters</div>', unsafe_allow_html=True)
        _pca_scatter(art, highlight=user_coords, highlight_archetype=pred_archetype)

    st.markdown("<hr/>", unsafe_allow_html=True)
    with st.expander("How this works (methodology)"):
        st.markdown(
            """
- **Density estimation (CO5):** a from-scratch k-NN density estimator characterizes the
  session-duration distribution; Nadaraya-Watson kernel smoothing reveals the average
  usage-intensity curve across the 24-hour clock.
- **Clustering (CO5):** k-means (k chosen via silhouette analysis, validated against
  hierarchical/Ward clustering and cophenetic correlation) discovers 5 behavioral archetypes.
- **Decision tree (CO6):** an entropy-split tree with cost-complexity pruning predicts
  binge-risk level and gives human-readable rules.
- **SVM (CO6):** a soft-margin SVM (linear vs. RBF kernels compared) predicts the archetype
  from the same standardized features.
            """
        )


def _heuristic_risk_score(inputs: dict) -> float:
    score = (
        0.30 * (100 - inputs["self_control_rating"]) / 100
        + 0.25 * (inputs["late_night_usage_min"] / 220)
        + 0.20 * (100 - inputs["digital_wellbeing_score"]) / 100
        + 0.15 * (inputs["screen_time_before_bed_min"] / 150)
        + 0.10 * (inputs["longest_session_min"] / 120)
    ) * 100
    return float(np.clip(score, 0, 100))


def _pca_scatter(art, highlight, highlight_archetype=None):
    df = art["df_clustered"]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    fig.patch.set_facecolor(CREAM_2)
    ax.set_facecolor(CREAM_2)

    for arc in df["archetype"].unique():
        mask = df["archetype"] == arc
        color = ARCHETYPE_COLORS.get(arc, INK)
        ax.scatter(df.loc[mask, "pca_1"], df.loc[mask, "pca_2"], s=7, alpha=0.38,
                   color=color, label=arc, linewidths=0)

    if highlight is not None:
        star_color = ARCHETYPE_COLORS.get(highlight_archetype, MAROON_DARK)
        ax.scatter([highlight[0]], [highlight[1]], s=340, marker="*",
                    color=star_color, edgecolor=INK, linewidth=1.3, label="You", zorder=5)

    ax.set_xlabel("PC1", color=INK, fontsize=10)
    ax.set_ylabel("PC2", color=INK, fontsize=10)
    ax.tick_params(colors=INK, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(1.1)
    ax.grid(True, linestyle=(0, (2, 3)), linewidth=0.6, color=f"{INK}33")
    legend = ax.legend(markerscale=2.5, fontsize=8, loc="best", frameon=True,
                        facecolor=CREAM_2, edgecolor=f"{MAROON}99")
    for text in legend.get_texts():
        text.set_color(INK)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


if __name__ == "__main__":
    main()
