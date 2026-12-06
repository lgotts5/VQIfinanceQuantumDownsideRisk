"""Experiment 1: the PM's model suggestions (tree ensembles, Bagged LR, Random Subspace LR).

Same setup as classical_baseline_demo.ipynb: 10% drop within 10 trading days, the notebook's
5 features, IONQ, most recent 25% of days as the test set. Then the same models on all 4
quantum stocks, walk-forward folds, and a check on how noisy a single test split is.

    python experiments/01_model_comparison.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import BASE, QUANTUM, SEED, build_group, lr, models, train_before, walk_forward

H = 10
VOL = "vol_20d alone (no model)"


def scores(train, test):
    out = {}
    for name, m in models().items():
        m.fit(train[BASE], train["label"])
        out[name] = roc_auc_score(test["label"], m.predict_proba(test[BASE])[:, 1])
    out[VOL] = roc_auc_score(test["label"], test["vol_20d"])   # rank days by recent volatility
    return out


q = build_group(QUANTUM)
ionq = q[q.ticker == "IONQ"]
print("Usable days per ticker:", q.ticker.value_counts().to_dict())

# 1-2. Notebook's single split, trained on IONQ only vs all 4 quantum stocks
dates = np.sort(ionq.index.unique())
cut = dates[int(len(dates) * 0.75)]
ionq_train, ionq_test = train_before(ionq, cut, H), ionq[ionq.index >= cut]
pooled_train, pooled_test = train_before(q, cut, H), q[q.index >= cut]
print(f"Test period starts {pd.Timestamp(cut).date()} | IONQ train {len(ionq_train)} rows, "
      f"pooled train {len(pooled_train)} rows")

table = pd.DataFrame({
    "IONQ-trained -> IONQ test": scores(ionq_train, ionq_test),
    "Pooled-trained -> IONQ test": scores(pooled_train, ionq_test),
    "IONQ-trained -> all-4 test": scores(ionq_train, pooled_test),
    "Pooled-trained -> all-4 test": scores(pooled_train, pooled_test),
}).round(3)
print("\n[1] Single split, test ROC AUC (0.5 = coin flip)")
print(table.to_string())

# 3. Walk-forward folds on all 4 quantum stocks
rows = []
for t0, test in walk_forward(q):
    rows.append({"test starts": pd.Timestamp(t0).date(), "decline rate": round(test.label.mean(), 2),
                 **{k: round(v, 3) for k, v in scores(train_before(q, t0, H), test).items()}})
wf = pd.DataFrame(rows).set_index("test starts")
print("\n[2] Walk-forward, trained and tested on all 4 quantum stocks, ROC AUC per fold")
print(wf.T.to_string())
print("\nWalk-forward summary")
summary = wf.drop(columns="decline rate").agg(["mean", "std", "min", "max"]).T.round(3)
print(summary.sort_values("mean", ascending=False).to_string())

# 4. How noisy is one test split? Block bootstrap of LR's IONQ test AUC
p = lr().fit(ionq_train[BASE], ionq_train["label"]).predict_proba(ionq_test[BASE])[:, 1]
y = ionq_test["label"].values
rng = np.random.default_rng(SEED)
block, n = 20, len(y)
aucs = []
for _ in range(2000):
    starts = rng.integers(0, n - block, n // block + 1)
    idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
    if y[idx].min() != y[idx].max():
        aucs.append(roc_auc_score(y[idx], p[idx]))
lo, hi = np.percentile(aucs, [5, 95])
print(f"\n[3] IONQ single-split LR test AUC {roc_auc_score(y, p):.3f}, "
      f"90% block-bootstrap interval [{lo:.3f}, {hi:.3f}]")
