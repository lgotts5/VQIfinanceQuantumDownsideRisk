"""Experiment 3: which feature groups help?

Walk-forward on the 4 quantum stocks pooled. Adds each group to the notebook's 5 features:
longer price history, market/macro, earnings calendar. Runs for two labels:
10% drop within 10 days (notebook) and 20% within 30 days.

    python experiments/03_feature_groups.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import ALL, BASE, EARN, MARKET, PRICE, QUANTUM, build_group, models, train_before, walk_forward

NAMES = {"LR": "Logistic regression", "RF": "Random forest", "GB": "Gradient boosting",
         "SVM": "SVM (RBF kernel)"}
SETS = {"base 5": BASE, "+ price history": BASE + PRICE, "+ market/macro": BASE + MARKET,
        "+ earnings": BASE + EARN, "all": ALL}


def run(horizon, drop):
    q = build_group(QUANTUM, horizon=horizon, drop=drop, required=ALL)
    folds = [(train_before(q, t0, horizon), test) for t0, test in walk_forward(q)]

    auc = {}
    for sname, feats in SETS.items():
        for short, name in NAMES.items():
            auc[(sname, short)] = np.array([
                roc_auc_score(test["label"],
                              models(name)[name].fit(train[feats], train["label"])
                              .predict_proba(test[feats])[:, 1])
                for train, test in folds])
    vol = np.mean([roc_auc_score(t["label"], t["vol_20d"]) for _, t in folds])

    rows = []
    for sname, feats in SETS.items():
        row = {"features": sname, "n": len(feats)}
        for short in NAMES:
            a, b = auc[(sname, short)], auc[("base 5", short)]
            row[short] = f"{a.mean():.3f}" + ("" if sname == "base 5" else f" ({(a > b).sum()}/5)")
        rows.append(row)
    print(f"\n=== {drop:.0%} drop within {horizon} trading days | {len(q)} rows, "
          f"{q.label.mean():.0%} positive | vol_20d alone = {vol:.3f}")
    print("Mean walk-forward AUC; (k/5) = folds where it beat base 5 for that model")
    print(pd.DataFrame(rows).set_index("features").to_string())

    single = {}
    for f in ALL:
        s = np.mean([roc_auc_score(t["label"], t[f]) for _, t in folds])
        single[f] = max(s, 1 - s)
    print("\nStrongest single features (AUC of ranking by that feature alone, either direction):")
    print(pd.Series(single).sort_values(ascending=False).head(8).round(3).to_string())

    print("\nDecline rate when the feature is in its bottom vs top third:")
    for f in ["vol_20d", "ret_60d", "hyg_ret_20d", "smh_ret_20d", "vix"]:
        lo, hi = q[f].quantile([1 / 3, 2 / 3])
        print(f"  {f:12s} bottom {q.loc[q[f] <= lo, 'label'].mean():.0%}   top {q.loc[q[f] >= hi, 'label'].mean():.0%}")
    return q


q = run(10, 0.10)
run(30, 0.20)

# Old vs new setup on the notebook's exact test period (IONQ, 10% / 10 days)
cut = pd.Timestamp("2025-07-25")
test = q[(q.index >= cut) & (q.ticker == "IONQ")]
setups = {
    "Notebook: IONQ-only training, base 5": (train_before(q[q.ticker == "IONQ"], cut, 10), BASE),
    "New: 4 stocks pooled, base 5 + market/macro": (train_before(q, cut, 10), BASE + MARKET),
}
print(f"\n=== Notebook's test period: IONQ {test.index.min().date()} to {test.index.max().date()}")
print(pd.DataFrame({
    label: {short: roc_auc_score(test["label"], models(name)[name].fit(train[feats], train["label"])
                                 .predict_proba(test[feats])[:, 1])
            for short, name in NAMES.items()}
    for label, (train, feats) in setups.items()
}).T.round(3).to_string())
print(f"vol_20d alone: {roc_auc_score(test['label'], test['vol_20d']):.3f}")
