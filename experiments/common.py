"""Shared setup for the experiments: tickers, features, labels, models, walk-forward folds.

Run from the repo root after downloading the data:
    python experiments/download_data.py
    python experiments/01_model_comparison.py
"""
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (BaggingClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

DATA = Path(__file__).resolve().parent.parent / "data" / "raw" / "experiments"
SEED = 42
END = "2026-11-05"   # download end date (exclusive), matching the notebook's data

# Each stock starts after its de-SPAC merger or Nasdaq uplisting,
# so the flat pre-merger trust prices are left out.
QUANTUM = {"IONQ": "2021-10-01", "RGTI": "2022-03-02", "QBTS": "2022-08-08", "QUBT": "2021-07-15"}
# High-volatility peers used to test "more data"
PEERS = {"PLTR": None, "AI": None, "UPST": None, "AFRM": None, "COIN": None, "HOOD": None,
         "MARA": None, "RIOT": None, "PLUG": None, "TSLA": None, "RKLB": "2021-08-25", "SOUN": None}
MARKET_TICKERS = ["SPY", "SMH", "IWO", "HYG", "^VIX", "^TNX"]

# Feature groups
BASE = ["ret_1d", "ret_5d", "vol_20d", "volume_change", "dist_from_high"]          # notebook's 5
PRICE = ["vol_5d", "vol_60d", "vol_ratio", "downside_vol_20d", "ret_20d", "ret_60d", "dist_from_high_60d"]
MARKET = ["spy_ret_5d", "spy_ret_20d", "smh_ret_20d", "iwo_ret_20d", "hyg_ret_20d",
          "vix", "vix_chg_5d", "tnx_chg_20d", "beta_iwo_60d"]
EARN = ["days_to_earnings", "earnings_in_horizon", "days_since_earnings"]
ALL = BASE + PRICE + MARKET + EARN


@lru_cache
def load_market():
    return pd.concat({t.strip("^"): pd.read_csv(DATA / "market" / f"{t.strip('^')}.csv",
                                                index_col="Date", parse_dates=True)["Close"]
                      for t in MARKET_TICKERS}, axis=1).ffill()


def build(ticker, start, horizon=10, drop=0.10, required=BASE):
    """One row per trading day: features known at that day's close, plus the label.

    label = 1 if the close falls at least `drop` below today's close at any point
    in the next `horizon` trading days (the notebook's rule).
    Rows missing any `required` feature or the label are dropped.
    """
    df = pd.read_csv(DATA / "prices" / f"{ticker}.csv", index_col="Date", parse_dates=True)
    if start:
        df = df.loc[start:]
    df = df.copy()
    c, r = df["Close"], df["Close"].pct_change()

    # Base (notebook)
    df["ret_1d"], df["ret_5d"] = r, c.pct_change(5)
    df["vol_20d"] = r.rolling(20).std()
    df["volume_change"] = df["Volume"] / df["Volume"].rolling(20).mean() - 1
    df["dist_from_high"] = c / c.rolling(20).max() - 1

    # Longer price history
    df["vol_5d"], df["vol_60d"] = r.rolling(5).std(), r.rolling(60).std()
    df["vol_ratio"] = df["vol_5d"] / df["vol_60d"]
    df["downside_vol_20d"] = r.clip(upper=0).rolling(20).std()
    df["ret_20d"], df["ret_60d"] = c.pct_change(20), c.pct_change(60)
    df["dist_from_high_60d"] = c / c.rolling(60).max() - 1

    # Market / macro (same-day closes, known at time t)
    m = load_market().reindex(df.index).ffill()
    df["spy_ret_5d"], df["spy_ret_20d"] = m["SPY"].pct_change(5), m["SPY"].pct_change(20)
    df["smh_ret_20d"], df["iwo_ret_20d"] = m["SMH"].pct_change(20), m["IWO"].pct_change(20)
    df["hyg_ret_20d"] = m["HYG"].pct_change(20)
    df["vix"], df["vix_chg_5d"] = m["VIX"], m["VIX"].diff(5)
    df["tnx_chg_20d"] = m["TNX"].diff(20)
    iwo_r = m["IWO"].pct_change()
    df["beta_iwo_60d"] = r.rolling(60).cov(iwo_r) / iwo_r.rolling(60).var()

    # Earnings calendar (report dates are scheduled and announced in advance)
    earn_file = DATA / "earnings" / f"{ticker}.csv"
    if earn_file.exists():
        ed = pd.to_datetime(pd.read_csv(earn_file)["date"]).values
        pos = np.arange(len(df))
        ed_pos = np.searchsorted(df.index.values, ed)      # trading-day index of each report
        nxt = np.searchsorted(ed_pos, pos, side="left")
        prv = np.searchsorted(ed_pos, pos, side="right") - 1
        to_next = np.where(nxt < len(ed_pos), ed_pos[np.minimum(nxt, len(ed_pos) - 1)] - pos, 99)
        since = np.where(prv >= 0, pos - ed_pos[np.maximum(prv, 0)], 99)
        df["days_to_earnings"] = np.minimum(to_next, 60)
        df["earnings_in_horizon"] = (to_next <= horizon).astype(int)
        df["days_since_earnings"] = np.minimum(since, 60)
    else:
        df[EARN] = np.nan

    # Label
    future_min = c[::-1].rolling(horizon, min_periods=horizon).min()[::-1].shift(-1)
    df["fdd"] = future_min / c - 1
    df["label"] = (df["fdd"] <= -drop).astype(int)
    df["ticker"] = ticker
    return df.dropna(subset=list(required) + ["fdd"])


def build_group(tickers, **kw):
    return pd.concat([build(t, s, **kw) for t, s in tickers.items()]).sort_index()


class RankingSVC(SVC):
    """SVC whose predict_proba is a squashed decision score.

    The scripts score models with ROC AUC, which only needs a ranking, so this avoids
    SVC(probability=True) and its slow internal cross-validation. The outputs are not
    calibrated probabilities.
    """

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-self.decision_function(X)))
        return np.column_stack([1 - p, p])


def svm_rbf():
    """RBF-kernel SVM: the classical twin of the quantum kernel model (QSVC)."""
    return make_pipeline(StandardScaler(), RankingSVC(kernel="rbf", class_weight="balanced"))


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))


def all_models():
    return {
        "Logistic regression": lr(),
        "Decision tree (d3)": DecisionTreeClassifier(max_depth=3, min_samples_leaf=20,
                                                     class_weight="balanced", random_state=SEED),
        "Random forest": RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=20,
                                                class_weight="balanced", random_state=SEED, n_jobs=-1),
        "Extra trees": ExtraTreesClassifier(n_estimators=300, max_depth=4, min_samples_leaf=20,
                                            class_weight="balanced", random_state=SEED, n_jobs=-1),
        "Gradient boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                            min_samples_leaf=20, class_weight="balanced",
                                                            random_state=SEED),
        "SVM (RBF kernel)": svm_rbf(),
        "Bagged LR": BaggingClassifier(lr(), n_estimators=100, bootstrap=True,
                                       random_state=SEED, n_jobs=-1),
        "Random subspace LR": BaggingClassifier(lr(), n_estimators=100, bootstrap=False,
                                                max_features=3, random_state=SEED, n_jobs=-1),
    }


def models(*names):
    """Fresh, unfitted copies of the named models (all of them if no names given)."""
    every = all_models()
    return {n: every[n] for n in (names or every)}


def purge(df, horizon):
    """Drop each ticker's last `horizon` rows: their labels look past the train/test cut."""
    keep = df.groupby("ticker").cumcount(ascending=False).to_numpy() >= horizon
    return df[keep].sort_values("ticker", kind="stable")


def train_before(df, t0, horizon):
    return purge(df[df.index < t0], horizon)


def walk_forward(df, n_folds=5, start_frac=0.4):
    """Expanding-window folds: yields (t0, test rows) for consecutive test periods
    covering the last (1 - start_frac) of the dates in df."""
    dates = np.sort(df.index.unique())
    edges = np.linspace(int(len(dates) * start_frac), len(dates), n_folds + 1).astype(int)
    for k in range(n_folds):
        t0 = dates[edges[k]]
        t1 = dates[edges[k + 1]] if k < n_folds - 1 else dates[-1] + np.timedelta64(1, "D")
        yield t0, df[(df.index >= t0) & (df.index < t1)]
