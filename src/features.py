"""
features_manual_woe.py — WOE/IV pipeline with NO external dependencies.
Uses sklearn DecisionTreeClassifier for optimal binning boundaries,
then computes WOE/IV with pure pandas/numpy.

Drop-in replacement for features.py if optbinning cannot be installed.
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.tree import DecisionTreeClassifier


# ---------------------------------------------------------------------------
# WOE/IV helpers
# ---------------------------------------------------------------------------

def _compute_woe_iv(x: pd.Series, y: pd.Series, bins) -> pd.DataFrame:
    """
    Given bin boundaries, compute WOE and IV for a single feature.
    NaN values are treated as a separate 'Missing' bin.
    """
    eps = 1e-6
    total_bad  = (y == 1).sum()
    total_good = (y == 0).sum()

    missing_mask = x.isna()
    x_valid = x[~missing_mask]
    y_valid = y[~missing_mask]

    # Assign bins
    if len(bins) > 2:
        labels = pd.cut(x_valid, bins=bins, include_lowest=True)
    else:
        labels = pd.Series(['All'] * len(x_valid), index=x_valid.index)

    records = []
    for bin_label, grp_y in y_valid.groupby(labels, observed=True):
        bad  = (grp_y == 1).sum()
        good = (grp_y == 0).sum()
        bad_pct  = bad  / total_bad  + eps
        good_pct = good / total_good + eps
        woe = np.log(bad_pct / good_pct)
        iv  = (bad_pct - good_pct) * woe
        records.append({'bin': str(bin_label), 'count': len(grp_y),
                        'bad': bad, 'good': good, 'woe': woe, 'iv': iv,
                        'missing': False})

    # Missing bin
    if missing_mask.sum() > 0:
        y_miss = y[missing_mask]
        bad  = (y_miss == 1).sum()
        good = (y_miss == 0).sum()
        bad_pct  = bad  / total_bad  + eps
        good_pct = good / total_good + eps
        woe = np.log(bad_pct / good_pct)
        iv  = (bad_pct - good_pct) * woe
        records.append({'bin': 'Missing', 'count': len(y_miss),
                        'bad': bad, 'good': good, 'woe': woe, 'iv': iv,
                        'missing': True})

    return pd.DataFrame(records)


def _get_tree_bins(x: pd.Series, y: pd.Series,
                   max_n_bins: int = 10, min_bin_size: float = 0.05) -> list:
    """Use a shallow decision tree to find optimal split points."""
    valid = ~x.isna()
    x_v = x[valid].values.reshape(-1, 1)
    y_v = y[valid].values
    if len(x_v) == 0 or len(np.unique(y_v)) < 2:
        return [-np.inf, np.inf]

    min_samples = max(int(min_bin_size * len(x_v)), 1)
    tree = DecisionTreeClassifier(
        max_leaf_nodes=max_n_bins,
        min_samples_leaf=min_samples,
        random_state=42,
    )
    tree.fit(x_v, y_v)

    thresholds = np.unique(tree.tree_.threshold[tree.tree_.threshold != -2])
    if len(thresholds) == 0:
        return [-np.inf, np.inf]

    return [-np.inf] + sorted(thresholds.tolist()) + [np.inf]


def _iv_strength_label(iv: float) -> str:
    if iv < 0.02:   return "Useless"
    elif iv < 0.10: return "Weak"
    elif iv < 0.30: return "Medium"
    elif iv < 0.50: return "Strong"
    else:           return "Very Strong (check for overfitting)"


# ---------------------------------------------------------------------------
# WOE Feature Pipeline
# ---------------------------------------------------------------------------

class WOEFeaturePipeline:
    """
    WOE/IV feature engineering pipeline — pure sklearn/pandas/numpy.
    No optbinning dependency. Uses DecisionTree for optimal bin boundaries.

    Parameters
    ----------
    min_iv        : float  IV threshold for feature selection (default 0.02)
    min_bin_size  : float  Minimum bin population fraction (default 0.05)
    max_n_bins    : int    Maximum bins per feature (default 10)
    monotonic_trend : str  Ignored (kept for API compatibility)
    """

    def __init__(self, min_iv=0.02, min_bin_size=0.05,
                 max_n_bins=10, monotonic_trend='auto_asc_desc'):
        self.min_iv         = min_iv
        self.min_bin_size   = min_bin_size
        self.max_n_bins     = max_n_bins
        self.monotonic_trend = monotonic_trend

        self.bins_        = {}   # feature -> bin boundaries or category map
        self.woe_maps_    = {}   # feature -> {bin_label: woe_value}
        self.iv_table_    = None
        self.selected_features_  = None
        self.feature_names_      = None
        self.cat_cols_           = None

    def fit(self, X: pd.DataFrame, y: pd.Series, cat_cols: list = None):
        self.feature_names_ = list(X.columns)
        self.cat_cols_      = set(cat_cols or [])
        y = y.reset_index(drop=True)

        iv_records = []
        for feat in self.feature_names_:
            x = X[feat].reset_index(drop=True)
            try:
                if feat in self.cat_cols_ or x.dtype == object:
                    bins, woe_map, iv_total = self._fit_categorical(x, y)
                else:
                    bins, woe_map, iv_total = self._fit_numerical(x, y)
                self.bins_[feat]     = bins
                self.woe_maps_[feat] = woe_map
            except Exception:
                iv_total = 0.0
                self.bins_[feat]     = None
                self.woe_maps_[feat] = {}
            iv_records.append({'feature': feat, 'iv': round(iv_total, 6)})

        self.iv_table_ = (
            pd.DataFrame(iv_records)
            .sort_values('iv', ascending=False)
            .reset_index(drop=True)
        )
        self.iv_table_['iv_strength'] = self.iv_table_['iv'].apply(_iv_strength_label)
        self.selected_features_ = (
            self.iv_table_[self.iv_table_['iv'] >= self.min_iv]['feature'].tolist()
        )
        return self

    def _fit_numerical(self, x, y):
        bins    = _get_tree_bins(x, y, self.max_n_bins, self.min_bin_size)
        tbl     = _compute_woe_iv(x, y, bins)
        iv_total = tbl['iv'].sum()

        # Build WOE map: bin boundary string -> woe
        woe_map = {}
        valid   = ~x.isna()
        if len(bins) > 2:
            labels = pd.cut(x[valid], bins=bins, include_lowest=True)
            for lbl, woe in zip(tbl[~tbl['missing']]['bin'],
                                 tbl[~tbl['missing']]['woe']):
                woe_map[lbl] = woe
        else:
            overall_woe = tbl[~tbl['missing']]['woe'].values[0] if len(tbl[~tbl['missing']]) else 0
            woe_map['__all__'] = overall_woe

        if tbl['missing'].any():
            woe_map['__missing__'] = tbl[tbl['missing']]['woe'].values[0]

        return bins, woe_map, iv_total

    def _fit_categorical(self, x, y):
        eps = 1e-6
        total_bad  = (y == 1).sum()
        total_good = (y == 0).sum()

        woe_map  = {}
        iv_total = 0.0
        x_str = x.fillna('__missing__').astype(str)

        for cat, grp_y in y.groupby(x_str, sort=False):
            bad  = (grp_y == 1).sum()
            good = (grp_y == 0).sum()
            bad_pct  = bad  / total_bad  + eps
            good_pct = good / total_good + eps
            woe = np.log(bad_pct / good_pct)
            iv_total += (bad_pct - good_pct) * woe
            woe_map[cat] = woe

        return None, woe_map, iv_total

    def transform(self, X: pd.DataFrame, selected_only: bool = True) -> pd.DataFrame:
        if self.iv_table_ is None:
            raise RuntimeError("Pipeline not fitted.")

        features = self.selected_features_ if selected_only else self.feature_names_
        result   = {}

        for feat in features:
            x       = X[feat].reset_index(drop=True)
            bins    = self.bins_.get(feat)
            woe_map = self.woe_maps_.get(feat, {})

            if feat in self.cat_cols_ or x.dtype == object:
                x_str = x.fillna('__missing__').astype(str)
                result[feat + '_WOE'] = x_str.map(woe_map).fillna(0.0)
            else:
                woe_col = pd.Series(np.nan, index=x.index)
                missing_mask = x.isna()

                if '__missing__' in woe_map:
                    woe_col[missing_mask] = woe_map['__missing__']

                if bins and len(bins) > 2:
                    labels = pd.cut(x[~missing_mask], bins=bins, include_lowest=True)
                    label_strs = labels.astype(str)
                    woe_col[~missing_mask] = label_strs.map(woe_map).fillna(0.0)
                elif '__all__' in woe_map:
                    woe_col[~missing_mask] = woe_map['__all__']

                woe_col = woe_col.fillna(0.0)
                result[feat + '_WOE'] = woe_col

        return pd.DataFrame(result)

    def fit_transform(self, X, y, cat_cols=None):
        return self.fit(X, y, cat_cols).transform(X)

    def get_iv_table(self):
        if self.iv_table_ is None:
            raise RuntimeError("Pipeline not fitted.")
        return self.iv_table_.copy()

    def get_selected_features(self, min_iv=None):
        threshold = min_iv if min_iv is not None else self.min_iv
        return self.iv_table_[self.iv_table_['iv'] >= threshold]['feature'].tolist()

    def get_binning_table(self, feature_name: str) -> pd.DataFrame:
        """Return WOE map as a simple table (replaces OptBinning binning_table)."""
        woe_map = self.woe_maps_.get(feature_name, {})
        return pd.DataFrame([
            {'Bin': k, 'WoE': v} for k, v in woe_map.items()
        ])


# ---------------------------------------------------------------------------
# Supplementary table feature engineering (unchanged)
# ---------------------------------------------------------------------------

def build_bureau_features(bureau: pd.DataFrame) -> pd.DataFrame:
    b   = bureau.copy()
    grp = b.groupby("SK_ID_CURR")

    feats = grp.agg(
        BUREAU_LOAN_COUNT           = ("SK_ID_BUREAU",           "count"),
        BUREAU_AMT_CREDIT_SUM       = ("AMT_CREDIT_SUM",         "sum"),
        BUREAU_AMT_CREDIT_SUM_DEBT  = ("AMT_CREDIT_SUM_DEBT",    "sum"),
        BUREAU_AMT_CREDIT_SUM_OVERDUE=("AMT_CREDIT_SUM_OVERDUE", "sum"),
        BUREAU_AMT_CREDIT_MAX_OVERDUE=("AMT_CREDIT_MAX_OVERDUE", "max"),
        BUREAU_DAYS_CREDIT_MEAN     = ("DAYS_CREDIT",            "mean"),
        BUREAU_DAYS_CREDIT_ENDDATE_MEAN=("DAYS_CREDIT_ENDDATE",  "mean"),
        BUREAU_CNT_CREDIT_PROLONG_SUM=("CNT_CREDIT_PROLONG",     "sum"),
        BUREAU_CREDIT_DAY_OVERDUE_MAX=("CREDIT_DAY_OVERDUE",     "max"),
    ).reset_index()

    active_mask = bureau["CREDIT_ACTIVE"] == "Active"
    feats["BUREAU_ACTIVE_COUNT"] = (
        bureau[active_mask].groupby("SK_ID_CURR")["SK_ID_BUREAU"]
        .count().reindex(feats["SK_ID_CURR"], fill_value=0).values
    )
    feats["BUREAU_CLOSED_COUNT"] = (
        bureau[~active_mask].groupby("SK_ID_CURR")["SK_ID_BUREAU"]
        .count().reindex(feats["SK_ID_CURR"], fill_value=0).values
    )
    feats["BUREAU_ANY_DPD"] = (feats["BUREAU_CREDIT_DAY_OVERDUE_MAX"] > 0).astype(int)
    feats["BUREAU_DEBT_CREDIT_RATIO"] = (
        feats["BUREAU_AMT_CREDIT_SUM_DEBT"]
        / feats["BUREAU_AMT_CREDIT_SUM"].replace(0, np.nan)
    )
    return feats


def build_prev_app_features(prev: pd.DataFrame) -> pd.DataFrame:
    grp   = prev.groupby("SK_ID_CURR")
    feats = grp.agg(
        PREV_APP_COUNT            = ("SK_ID_PREV",       "count"),
        PREV_AMT_CREDIT_MEAN      = ("AMT_CREDIT",       "mean"),
        PREV_AMT_ANNUITY_MEAN     = ("AMT_ANNUITY",      "mean"),
        PREV_AMT_APPLICATION_MEAN = ("AMT_APPLICATION",  "mean"),
        PREV_AMT_DOWN_PAYMENT_MEAN= ("AMT_DOWN_PAYMENT", "mean"),
        PREV_DAYS_DECISION_MEAN   = ("DAYS_DECISION",    "mean"),
        PREV_DAYS_DECISION_MIN    = ("DAYS_DECISION",    "min"),
    ).reset_index()

    approved = prev[prev["NAME_CONTRACT_STATUS"] == "Approved"]
    refused  = prev[prev["NAME_CONTRACT_STATUS"] == "Refused"]
    feats["PREV_APPROVED_COUNT"] = (
        approved.groupby("SK_ID_CURR")["SK_ID_PREV"]
        .count().reindex(feats["SK_ID_CURR"], fill_value=0).values
    )
    feats["PREV_REFUSED_COUNT"] = (
        refused.groupby("SK_ID_CURR")["SK_ID_PREV"]
        .count().reindex(feats["SK_ID_CURR"], fill_value=0).values
    )
    feats["PREV_APPROVAL_RATE"] = feats["PREV_APPROVED_COUNT"] / feats["PREV_APP_COUNT"]
    feats["PREV_CREDIT_APP_RATIO"] = (
        feats["PREV_AMT_CREDIT_MEAN"]
        / feats["PREV_AMT_APPLICATION_MEAN"].replace(0, np.nan)
    )
    return feats


def build_installments_features(inst: pd.DataFrame) -> pd.DataFrame:
    days_late    = (inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]).clip(lower=0)
    payment_diff = inst["AMT_INSTALMENT"] - inst["AMT_PAYMENT"]
    inst = inst.assign(DAYS_LATE=days_late, PAYMENT_DIFF=payment_diff)

    grp   = inst.groupby("SK_ID_CURR")
    feats = grp.agg(
        INST_DAYS_LATE_MEAN     = ("DAYS_LATE",      "mean"),
        INST_DAYS_LATE_MAX      = ("DAYS_LATE",      "max"),
        INST_DAYS_LATE_SUM      = ("DAYS_LATE",      "sum"),
        INST_PAYMENT_DIFF_MEAN  = ("PAYMENT_DIFF",   "mean"),
        INST_PAYMENT_DIFF_SUM   = ("PAYMENT_DIFF",   "sum"),
        INST_AMT_PAYMENT_SUM    = ("AMT_PAYMENT",    "sum"),
        INST_AMT_INSTALMENT_SUM = ("AMT_INSTALMENT", "sum"),
    ).reset_index()

    feats["INST_PAYMENT_RATIO"] = (
        feats["INST_AMT_PAYMENT_SUM"]
        / feats["INST_AMT_INSTALMENT_SUM"].replace(0, np.nan)
    )
    return feats
