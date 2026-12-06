"""Experiment 2: does more training data help?

The test set is always the 4 quantum stocks (walk-forward folds). Only the training data changes:
each stock on its own history, the 4 quantum stocks pooled, and pooled plus 12 high-volatility
peer stocks. A learning curve adds peers a few at a time.

    python experiments/02_more_data.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import BASE, PEERS, QUANTUM, SEED, build, build_group, models, train_before, walk_forward

H = 10
NAMES = ["Logistic regression", "Decision tree (d3)", "Random forest", "Extra trees", "Gradient boosting"]


def fold_auc(train, test, name):
    m = models(name)[name].fit(train[BASE], train["label"])
    return roc_auc_score(test["label"], m.predict_proba(test[BASE])[:, 1])


q = build_group(QUANTUM)
peers = {t: build(t, s) for t, s in PEERS.items()}
p_all = pd.concat(peers.values()).sort_index()
p_recent = p_all[p_all.index >= "2021-07-15"]       # same calendar window as the quantum stocks
folds = list(walk_forward(q))

# 1. Quantum only vs adding peers
train_sets = {
    "Quantum 4 only": q,
    "+ 12 peers (2021 on)": pd.concat([q, p_recent]),
    "+ 12 peers (all years)": pd.concat([q, p_all]),
}
print("Training rows at the last fold:",
      {k: len(train_before(df, folds[-1][0], H)) for k, df in train_sets.items()})
table = {k: {n: np.mean([fold_auc(train_before(df, t0, H), test, n) for t0, test in folds]) for n in NAMES}
         for k, df in train_sets.items()}
table["(vol_20d alone)"] = {n: np.mean([roc_auc_score(t["label"], t["vol_20d"]) for _, t in folds])
                            for n in NAMES}
print("\n[1] Mean walk-forward test AUC on the 4 quantum stocks")
print(pd.DataFrame(table).round(3).to_string())

# 2. Learning curve: add k random peers (all years), 5 random draws each
lc_names = ["Logistic regression", "Random forest", "Gradient boosting"]
rng = np.random.default_rng(SEED)
rows = []
for k in [0, 2, 4, 8, 12]:
    draws = [[]] if k == 0 else [list(PEERS)] if k == len(PEERS) else \
        [list(rng.choice(list(PEERS), k, replace=False)) for _ in range(5)]
    res, n_rows = {n: [] for n in lc_names}, []
    for chosen in draws:
        pool = pd.concat([q] + [peers[t] for t in chosen])
        for t0, test in folds:
            train = train_before(pool, t0, H)
            n_rows.append(len(train))
            for n in lc_names:
                res[n].append(fold_auc(train, test, n))
    rows.append({"peers added": k, "avg train rows": int(np.mean(n_rows)),
                 **{n: round(np.mean(v), 3) for n, v in res.items()}})
print("\n[2] Learning curve: mean AUC vs number of peer stocks added (5 random draws each)")
print(pd.DataFrame(rows).set_index("peers added").to_string())

# 3. Each quantum stock: trained on its own history vs on all 4 pooled
rows = []
for n in ["Logistic regression", "Random forest", "Gradient boosting"]:
    for t in QUANTUM:
        own, pooled = [], []
        for t0, test in folds:
            te = test[test.ticker == t]
            if te.label.nunique() < 2:
                continue
            own.append(fold_auc(train_before(q[q.ticker == t], t0, H), te, n))
            pooled.append(fold_auc(train_before(q, t0, H), te, n))
        rows.append({"model": n, "ticker": t, "own only": np.mean(own), "pooled 4": np.mean(pooled)})
df = pd.DataFrame(rows)
print("\n[3] Own-history vs pooled training, mean walk-forward AUC per test ticker")
print(df.round(3).to_string(index=False))
print("\nAverage over tickers:")
print(df.groupby("model")[["own only", "pooled 4"]].mean().round(3).to_string())
