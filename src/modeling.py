"""
modeling.py — Scorecard Training & Point Scaling Utilities
Champion: Logistic Regression scorecard (regulatory interpretability)
Challenger: XGBoost
"""

import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression
import xgboost as xgb


# ---------------------------------------------------------------------------
# Scorecard point scaling
# ---------------------------------------------------------------------------

def scorecard_points(
    lr_model: LogisticRegression,
    feature_names: list,
    base_score: int = 600,
    base_odds: float = 20.0,
    pdo: int = 20,
) -> pd.DataFrame:
    """
    Convert Logistic Regression coefficients to scorecard points.

    Standard banking scaling formula:
        Factor  = PDO / ln(2)
        Offset  = Base Score - Factor * ln(Base Odds)
        Score   = Offset - Factor * ln(p / (1 - p))

    Points per variable:
        Points_i = -(beta_i * WOE_ij + intercept / n) * Factor

    Parameters
    ----------
    lr_model    : fitted LogisticRegression (trained on WOE features)
    feature_names : list of WOE feature names (same order as model)
    base_score  : int, score at base odds (default 600)
    base_odds   : float, good:bad ratio at base score (default 20 → 1:20)
    pdo         : int, points to double the odds (default 20)

    Returns
    -------
    pd.DataFrame with feature, coefficient, and scorecard_points columns.
    """
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)

    coef = lr_model.coef_[0]
    intercept = lr_model.intercept_[0]
    n = len(feature_names)

    records = []
    for feat, beta in zip(feature_names, coef):
        # Distribute intercept equally across features
        points = -(beta + intercept / n) * factor
        records.append({
            "feature": feat,
            "coefficient": round(beta, 6),
            "scorecard_points": round(points, 2),
        })

    scorecard = pd.DataFrame(records).sort_values("scorecard_points")
    scorecard["factor"] = factor
    scorecard["offset"] = round(offset, 2)
    return scorecard


def score_from_woe(
    X_woe: pd.DataFrame,
    scorecard: pd.DataFrame,
) -> pd.Series:
    """
    Assign scorecard points to a WOE-transformed dataset.

    Parameters
    ----------
    X_woe     : pd.DataFrame, WOE features (columns = feature_WOE names)
    scorecard : pd.DataFrame, output of scorecard_points()

    Returns
    -------
    pd.Series of total scores per applicant.
    """
    offset = scorecard["offset"].iloc[0]
    factor = scorecard["factor"].iloc[0]

    # Map feature names: scorecard uses raw names, X_woe has _WOE suffix
    scores = pd.Series(offset, index=X_woe.index, dtype=float)
    for _, row in scorecard.iterrows():
        woe_col = row["feature"] if row["feature"].endswith("_WOE") else row["feature"] + "_WOE"
        if woe_col in X_woe.columns:
            scores -= row["coefficient"] * factor * X_woe[woe_col]

    return scores


def pd_to_score(
    pd_value,
    base_score: int = 600,
    base_odds: float = 20.0,
    pdo: int = 20,
):
    """Convert PD probability (scalar or array) to scorecard score."""
    pd_arr = np.asarray(pd_value, dtype=float)
    pd_arr = np.clip(pd_arr, 1e-6, 1 - 1e-6)
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    odds = (1 - pd_arr) / pd_arr  # good-to-bad odds
    return offset + factor * np.log(odds)


def score_to_pd(
    score,
    base_score: int = 600,
    base_odds: float = 20.0,
    pdo: int = 20,
):
    """Convert scorecard score (scalar or array) to PD probability."""
    score_arr = np.asarray(score, dtype=float)
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    log_odds = (score_arr - offset) / factor   # log good-to-bad odds
    odds = np.exp(log_odds)
    return 1.0 / (1.0 + odds)


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------

def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    C: float = 0.1,
    max_iter: int = 1000,
    random_state: int = 42,
) -> LogisticRegression:
    """
    Train champion Logistic Regression scorecard model.

    Uses L2 regularisation and balanced class weights to handle
    the typical ~8% default rate imbalance in retail credit portfolios.
    """
    lr = LogisticRegression(
        C=C,
        solver="lbfgs",
        max_iter=max_iter,
        random_state=random_state,
        class_weight="balanced",
    )
    lr.fit(X_train, y_train)
    return lr


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame = None,
    y_val: pd.Series = None,
    params: dict = None,
    n_estimators: int = 300,
    early_stopping_rounds: int = 30,
    random_state: int = 42,
) -> xgb.XGBClassifier:
    """
    Train challenger XGBoost model.

    scale_pos_weight is set automatically from class distribution to
    handle imbalanced targets without resampling.
    """
    scale_pos_weight = float((y_train == 0).sum()) / float((y_train == 1).sum())

    default_params = {
        "n_estimators": n_estimators,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 50,
        "gamma": 1,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "scale_pos_weight": scale_pos_weight,
        "random_state": random_state,
        "eval_metric": "auc",
        "early_stopping_rounds": early_stopping_rounds,
        "verbosity": 0,
    }
    if params:
        default_params.update(params)

    model = xgb.XGBClassifier(**default_params)

    if X_val is not None and y_val is not None:
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
    else:
        # Remove early_stopping_rounds if no eval set
        default_params.pop("early_stopping_rounds", None)
        model = xgb.XGBClassifier(**default_params)
        model.fit(X_train, y_train)

    return model


def save_model(model, path: str):
    """Persist a fitted model with joblib."""
    joblib.dump(model, path)
    print(f"Saved: {path}")


def load_model(path: str):
    """Load a persisted model."""
    return joblib.load(path)
