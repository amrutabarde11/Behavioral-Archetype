"""
CO5 — Nonparametric density estimation (Build Plan step 3).

1. k-NN density estimator implemented FROM SCRATCH (no sklearn.neighbors
   density helpers) applied to session-duration distributions.
2. Nadaraya-Watson kernel regression/smoothing applied to time-of-day usage
   curves (average usage intensity as a smooth function of hour-of-day).
"""
import os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# 1) k-NN nonparametric density estimation, implemented from scratch
# ----------------------------------------------------------------------
def knn_density_estimate(sample: np.ndarray, query_points: np.ndarray, k: int = 30):
    """
    Classic Fix-Hodges / Loftsgaarden-Quesenberry k-NN density estimator.

    For a 1-D sample of size n, the density estimate at point x is:
        f_hat(x) = k / (n * 2 * r_k(x))
    where r_k(x) is the distance from x to its k-th nearest neighbour in
    the sample. This is derived from the fact that the volume of a 1-D
    ball (interval) of radius r_k(x) that captures exactly k of the n
    sample points is 2 * r_k(x), and density ~ (points in region) / (n * volume).

    Implemented with pure numpy (no library density estimator).
    """
    sample = np.asarray(sample, dtype=float).reshape(-1)
    query_points = np.asarray(query_points, dtype=float).reshape(-1)
    n = sample.shape[0]
    densities = np.empty_like(query_points)

    for i, x in enumerate(query_points):
        dists = np.abs(sample - x)
        r_k = np.partition(dists, k - 1)[k - 1]   # distance to k-th nearest neighbour
        r_k = max(r_k, 1e-6)                       # avoid divide-by-zero
        densities[i] = k / (n * 2 * r_k)

    return densities


def choose_k(n, rule="sqrt"):
    """Common rule-of-thumb bandwidth-analog for k-NN density estimation."""
    if rule == "sqrt":
        return max(5, int(np.sqrt(n)))
    return max(5, int(n ** 0.4))


# ----------------------------------------------------------------------
# 2) Nadaraya-Watson kernel smoothing
# ----------------------------------------------------------------------
def gaussian_kernel(u):
    return np.exp(-0.5 * u ** 2) / np.sqrt(2 * np.pi)


def nadaraya_watson(x_train, y_train, x_query, bandwidth):
    """
    Nadaraya-Watson kernel-weighted average:
        m_hat(x) = sum_i K((x - x_i)/h) * y_i  /  sum_i K((x - x_i)/h)
    Implemented from scratch with a Gaussian kernel.
    """
    x_train = np.asarray(x_train, dtype=float).reshape(-1)
    y_train = np.asarray(y_train, dtype=float).reshape(-1)
    x_query = np.asarray(x_query, dtype=float).reshape(-1)

    estimates = np.empty_like(x_query)
    for i, x in enumerate(x_query):
        u = (x - x_train) / bandwidth
        weights = gaussian_kernel(u)
        denom = weights.sum()
        estimates[i] = (weights * y_train).sum() / denom if denom > 1e-12 else np.nan
    return estimates


def run(df: pd.DataFrame, out_dir=os.path.join(PROJECT_ROOT, "plots")):
    # ---- 1) kNN density of session duration ----
    durations = df["avg_session_duration_min"].values
    k = choose_k(len(durations))
    grid = np.linspace(durations.min(), durations.max(), 300)
    dens = knn_density_estimate(durations, grid, k=k)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(durations, bins=60, density=True, alpha=0.35, color="#4C72B0", label="Empirical histogram")
    ax.plot(grid, dens, color="#C44E52", lw=2, label=f"k-NN density estimate (k={k})")
    ax.set_xlabel("Average session duration (min)")
    ax.set_ylabel("Density")
    ax.set_title("k-NN Nonparametric Density Estimate: Session Duration")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{out_dir}/knn_density_session_duration.png", dpi=150)
    plt.close(fig)

    # ---- 2) Nadaraya-Watson smoothing of time-of-day usage curve ----
    # Build a scatter of (hour, usage intensity) using late-night + morning +
    # total screen time proxies distributed across the 24h clock via peak hour.
    hours = df["peak_usage_hour"].values
    intensity = df["total_screen_time_min"].values
    order = np.argsort(hours)
    hours_sorted = hours[order]
    intensity_sorted = intensity[order]

    query_hours = np.linspace(0, 24, 200)
    bandwidth = 1.5  # hours
    smoothed = nadaraya_watson(hours_sorted, intensity_sorted, query_hours, bandwidth)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(hours_sorted, intensity_sorted, s=4, alpha=0.15, color="gray", label="Raw usage points")
    ax.plot(query_hours, smoothed, color="#55A868", lw=2.5, label=f"Nadaraya-Watson (h={bandwidth})")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Total screen time (min)")
    ax.set_title("Nadaraya-Watson Kernel Smoothing: Usage vs. Time-of-Day")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{out_dir}/nadaraya_watson_time_of_day.png", dpi=150)
    plt.close(fig)

    return {
        "knn_k": k,
        "knn_density_range": (float(dens.min()), float(dens.max())),
        "nw_bandwidth": bandwidth,
    }


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(PROJECT_ROOT, "data/mobile_usage_engineered.csv"))
    stats = run(df)
    print(stats)
