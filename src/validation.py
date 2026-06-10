"""
validation.py — Model Validation Suite
KS Statistic, Gini Coefficient, PSI Monitoring, IFRS 9 Staging.

Aligned with OSFI E-23 model governance and IFRS 9 disclosure requirements.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
import warnings
warnings.filterwarnings('ignore')


# ---------------------------------------------------------------------------
# Discrimination metrics
# ---------------------------------------------------------------------------

def ks_statistic(y_true, y_prob) -> dict:
    """
    Kolmogorov-Smirnov statistic for credit model discrimination.

        KS = max | F_good(x) - F_bad(x) |

    Industry benchmarks (retail credit):
        KS > 0.40 — Excellent
        KS > 0.30 — Good
        KS > 0.20 — Acceptable
        KS < 0.20 — Poor

    Returns
    -------
    dict with keys: ks, threshold, ks_table (DataFrame with cumulative
    good/bad rates at each score cutoff).
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    df = pd.DataFrame({"y": y_true, "p": y_prob})
    df = df.sort_values("p", ascending=False).reset_index(drop=True)

    total_good = (df["y"] == 0).sum()
    total_bad = (df["y"] == 1).sum()

    df["cum_good_rate"] = (df["y"] == 0).cumsum() / total_good
    df["cum_bad_rate"] = (df["y"] == 1).cumsum() / total_bad
    df["ks"] = df["cum_bad_rate"] - df["cum_good_rate"]

    ks_val = df["ks"].max()
    ks_idx = df["ks"].idxmax()
    ks_threshold = df.loc[ks_idx, "p"]

    return {
        "ks": round(float(ks_val), 4),
        "threshold": round(float(ks_threshold), 4),
        "ks_table": df,
    }


def gini_coefficient(y_true, y_prob) -> float:
    """
    Gini coefficient = 2 * AUC - 1.

    Industry benchmarks (retail credit):
        Gini > 0.60 — Excellent
        Gini > 0.45 — Good
        Gini > 0.30 — Acceptable
    """
    auc = roc_auc_score(np.asarray(y_true), np.asarray(y_prob))
    return round(float(2 * auc - 1), 4)


def psi(
    expected,
    actual,
    bins: int = 10,
    epsilon: float = 1e-4,
) -> dict:
    """
    Population Stability Index (PSI).

        PSI = Σ (A_i - E_i) × ln(A_i / E_i)

    Stability thresholds:
        PSI < 0.10  — Stable, no action needed
        PSI 0.10–0.25 — Monitor, investigate shifts
        PSI > 0.25  — Unstable, model rebuild required

    Parameters
    ----------
    expected : array-like   Reference distribution (training period scores).
    actual   : array-like   Current distribution (monitoring period scores).
    bins     : int          Number of score bands (default 10).
    epsilon  : float        Smoothing constant to avoid log(0).

    Returns
    -------
    dict with keys: psi, flag, band_table (DataFrame).
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    # Build bins from expected distribution
    breakpoints = np.percentile(expected, np.linspace(0, 100, bins + 1))
    breakpoints = np.unique(breakpoints)

    exp_counts, _ = np.histogram(expected, bins=breakpoints)
    act_counts, _ = np.histogram(actual, bins=breakpoints)

    exp_pct = exp_counts / len(expected) + epsilon
    act_pct = act_counts / len(actual) + epsilon

    psi_contributions = (act_pct - exp_pct) * np.log(act_pct / exp_pct)
    psi_total = float(psi_contributions.sum())

    band_table = pd.DataFrame({
        "bin_lower": breakpoints[:-1].round(4),
        "bin_upper": breakpoints[1:].round(4),
        "expected_count": exp_counts,
        "actual_count": act_counts,
        "expected_pct": (exp_pct - epsilon).round(4),
        "actual_pct": (act_pct - epsilon).round(4),
        "psi_contribution": psi_contributions.round(6),
    })

    if psi_total < 0.10:
        flag = "Stable"
    elif psi_total < 0.25:
        flag = "Monitor"
    else:
        flag = "Unstable — Model Rebuild Required"

    return {
        "psi": round(psi_total, 4),
        "flag": flag,
        "band_table": band_table,
    }


# ---------------------------------------------------------------------------
# IFRS 9 staging
# ---------------------------------------------------------------------------

def ifrs9_staging(
    pd_series: pd.Series,
    stage2_threshold: float = 0.01,
    stage3_threshold: float = 0.20,
) -> pd.Series:
    """
    IFRS 9 Stage 1 / 2 / 3 classification based on 12-month PD.

    Stage 1  — PD < stage2_threshold   (12-month ECL; performing)
    Stage 2  — stage2_threshold ≤ PD < stage3_threshold
                                        (Lifetime ECL; SICR triggered)
    Stage 3  — PD ≥ stage3_threshold   (Lifetime ECL; credit-impaired)

    Default thresholds are illustrative (1% / 20%).  Production
    thresholds require calibration to portfolio through-the-cycle
    PD and the institution's SICR policy.

    Parameters
    ----------
    pd_series         : pd.Series of predicted default probabilities [0, 1].
    stage2_threshold  : float, Stage 1 → Stage 2 cutoff (default 0.01).
    stage3_threshold  : float, Stage 2 → Stage 3 cutoff (default 0.20).

    Returns
    -------
    pd.Categorical Series with labels 'Stage 1', 'Stage 2', 'Stage 3'.
    """
    return pd.cut(
        pd_series,
        bins=[-np.inf, stage2_threshold, stage3_threshold, np.inf],
        labels=["Stage 1", "Stage 2", "Stage 3"],
        right=False,
    )


def ifrs9_summary(stages: pd.Series, pd_series: pd.Series) -> pd.DataFrame:
    """
    Produce IFRS 9 staging summary table (count, %, mean PD per stage).
    """
    df = pd.DataFrame({"stage": stages, "pd": pd_series})
    summary = df.groupby("stage", observed=True).agg(
        count=("pd", "count"),
        mean_pd=("pd", "mean"),
        min_pd=("pd", "min"),
        max_pd=("pd", "max"),
    ).reset_index()
    summary["pct_of_portfolio"] = summary["count"] / summary["count"].sum()
    summary["mean_pd"] = summary["mean_pd"].round(4)
    summary["min_pd"] = summary["min_pd"].round(4)
    summary["max_pd"] = summary["max_pd"].round(4)
    summary["pct_of_portfolio"] = summary["pct_of_portfolio"].round(4)
    return summary


# ---------------------------------------------------------------------------
# Lift & rank-ordering
# ---------------------------------------------------------------------------

def decile_lift_table(y_true, y_prob, n_deciles: int = 10) -> pd.DataFrame:
    """
    Decile analysis table: rank-orders by predicted PD, shows actual
    default rate per band.

    Regulatory use: verifies model rank-ordering and separation power.
    Decile 1 = highest predicted risk.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    overall_dr = y_true.mean()

    df = pd.DataFrame({"y": y_true, "p": y_prob})
    df["decile"] = pd.qcut(df["p"].rank(method="first"), n_deciles,
                            labels=False, duplicates="drop")
    df["decile"] = n_deciles - 1 - df["decile"]   # 0 = highest risk

    table = (
        df.groupby("decile")
        .agg(count=("y", "count"), defaults=("y", "sum"), mean_pd=("p", "mean"))
        .reset_index()
        .sort_values("decile")
    )
    table["actual_dr"] = table["defaults"] / table["count"]
    table["lift"] = table["actual_dr"] / overall_dr
    table["cum_defaults"] = table["defaults"].cumsum()
    table["cum_default_pct"] = table["cum_defaults"] / table["defaults"].sum()
    table["decile_label"] = table["decile"].apply(lambda x: f"D{x+1:02d}")

    return table[["decile_label", "count", "defaults", "actual_dr",
                  "mean_pd", "lift", "cum_default_pct"]]


# ---------------------------------------------------------------------------
# Champion-challenger comparison
# ---------------------------------------------------------------------------

def model_comparison_report(y_true, models: dict) -> pd.DataFrame:
    """
    Side-by-side champion-challenger comparison.

    Parameters
    ----------
    y_true  : array-like, true binary labels.
    models  : dict of {model_name: y_prob_array}

    Returns
    -------
    pd.DataFrame with AUC, Gini, and KS for each model.
    """
    records = []
    for model_name, y_prob in models.items():
        auc = roc_auc_score(y_true, y_prob)
        gini = gini_coefficient(y_true, y_prob)
        ks = ks_statistic(y_true, y_prob)["ks"]
        records.append({
            "Model": model_name,
            "AUC-ROC": round(auc, 4),
            "Gini": round(gini, 4),
            "KS Statistic": round(ks, 4),
        })
    return pd.DataFrame(records)
