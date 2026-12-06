# Experiments: model, data, and feature tests

Follow-up to the classical baseline notebook. These scripts test the PM's suggestions
(tree ensembles, Bagged Logistic Regression, Random Subspace Logistic Regression, more data)
and which kinds of features improve the scores.

They're standalone and don't change `src/`.

## Purpose of this folder

This folder is for prototypes: quick scripts to test an idea and see whether it works.
Each script hardcodes its own settings. What works here gets moved into `src/`, the final
pipeline that reads every decision from `config.yaml`. This folder then stays as the record
of what we tried and why. See `src/README.md` for what to move and how to keep the two
consistent.

## How to run

From the repo root, with the project's requirements installed:

```
python experiments/download_data.py      # saves to data/raw/experiments/ (ignored by git)
python experiments/01_model_comparison.py
python experiments/02_more_data.py
python experiments/03_feature_groups.py
```

Shared code (tickers, features, labels, models, walk-forward folds) is in `common.py`.
Prices come from Yahoo Finance through 2026-11-04. Re-downloading later can shift results
slightly if Yahoo revises past prices.

## Setup

- **Label:** 1 if the stock closes at least 10% below today's close at any point in the next
  10 trading days, as in the notebook. Experiment 3 also uses 20% within 30 trading days.
  Both use the "any point" rule, which `config.yaml` now matches.
- **Stocks:** IONQ, RGTI, QBTS, QUBT. Each starts after its SPAC merger or Nasdaq listing,
  so flat pre-merger prices are excluded.
- **Score:** ROC AUC, the chance a model ranks a day that preceded a decline above a day
  that didn't. 0.5 is a coin flip.
- **Walk-forward:** 5 consecutive test periods from Sep 2023 to Oct 2026. Each model trains
  only on earlier dates, and each stock's last 10 (or 30) training days are dropped so no
  training label overlaps the test period.
- **Baseline:** "vol_20d alone" ranks days by recent volatility with no model at all.
  A model that can't beat it hasn't learned anything beyond "volatile stocks fall more".

## Results

An SVM with an RBF kernel (`svm_rbf()` in `common.py`) was added after these results were
recorded. It's the classical twin of the quantum kernel model. Rerun `01_model_comparison.py`
and `03_feature_groups.py` to see its scores.

### 1. Model suggestions (`01_model_comparison.py`)

Walk-forward, 4 quantum stocks, notebook's 5 features:

| Model | Mean AUC | Range across folds |
|---|---|---|
| *vol_20d alone* | *0.565* | 0.48–0.63 |
| Extra trees | 0.553 | 0.48–0.62 |
| Random subspace LR | 0.551 | 0.48–0.63 |
| Logistic regression | 0.550 | 0.48–0.62 |
| Bagged LR | 0.550 | 0.48–0.62 |
| Decision tree (depth 3) | 0.550 | 0.47–0.62 |
| Random forest | 0.536 | 0.44–0.60 |
| Gradient boosting | 0.532 | 0.42–0.60 |

- Bagged LR and Random Subspace LR score the same as plain LR. Bagging reduces variance,
  and logistic regression has little variance to begin with.
- Tree ensembles don't beat a single shallow tree.
- One test split is too noisy to rank models. LR's 0.483 on the notebook's split has a 90%
  block-bootstrap interval of 0.40–0.585.

### 2. More data (`02_more_data.py`)

Mean walk-forward AUC, always tested on the 4 quantum stocks:

| Training data | Rows | LR | Random forest | Gradient boosting |
|---|---|---|---|---|
| Each stock on its own history | ~1k | 0.550 | 0.498 | 0.491 |
| 4 quantum stocks pooled | ~4k | 0.538 | 0.531 | 0.528 |
| + 12 high-volatility peers | ~17–22k | 0.528 | 0.515 | 0.516 |

Peers: PLTR, AI, UPST, AFRM, COIN, HOOD, MARA, RIOT, PLUG, TSLA, RKLB, SOUN.

- Pooling the quantum stocks helps the tree models but not LR.
- Adding other high-volatility stocks makes every model worse, and scores keep falling as
  more peers are added.
- Labels overlap from one day to the next, so IONQ's ~1,250 days hold only about 125
  separate 10-day outcomes.

### 3. Feature groups (`03_feature_groups.py`)

Mean walk-forward AUC. (k/5) counts the folds where the model beat the same model on the
base 5 features. 10% drop within 10 days:

| Features | LR | Random forest | Gradient boosting |
|---|---|---|---|
| Base 5 | 0.563 | 0.545 | 0.545 |
| + price history (5–60 day vol and returns) | 0.534 (1/5) | 0.557 (3/5) | 0.551 (4/5) |
| **+ market/macro** (SPY, SMH, IWO, HYG, VIX, 10y yield) | 0.548 (2/5) | **0.605 (5/5)** | **0.592 (5/5)** |
| + earnings calendar | 0.561 (3/5) | 0.530 (2/5) | 0.539 (2/5) |
| All 24 | 0.556 (1/5) | 0.583 (2/5) | 0.569 (3/5) |
| *vol_20d alone* | *0.580* | | |

Base numbers differ slightly from the tables above because the 60-day features need more
history, so the earliest rows drop out.

- Market/macro features plus a tree model is the first setup to beat the volatility baseline.
  It improved in all 5 folds for both random forest and gradient boosting.
- Adding every feature at once does worse than adding the market group alone.
- Earnings dates don't help.
- Stocks up a lot over the past 60 days dropped more often afterwards (55% vs 46%).
  Weak high-yield bonds also preceded more drops (54% vs 45%).
- With the **20% / 30-day label, vol_20d alone (0.634) still beats every model.**
  Price history helps gradient boosting a little (0.570 → 0.603).

On the notebook's own test period (IONQ, Jul 2025–Oct 2026), the new setup (4 stocks pooled,
base + market/macro) raises random forest from 0.411 to 0.532 and gradient boosting from
0.424 to 0.542. vol_20d alone scores 0.563 there.

## Caveats

- About 24 comparisons were run, so some will look good by chance. The market/macro result is
  the most reliable because it held in 5 of 5 folds for both tree models.
- Even the best scores (~0.6) are weak to moderate.

## Suggested next steps

1. Add the market/macro features to `src/prepare.py` (tier 3).
2. Use walk-forward folds and a vol_20d baseline in `src/evaluate.py`.
3. Test the finance team's event data (tier 2), especially share offerings.
4. Pick the quantum model's 4 inputs from the strongest features: vol_20d, vol_60d, ret_60d,
   and a market feature such as hyg_ret_20d.
