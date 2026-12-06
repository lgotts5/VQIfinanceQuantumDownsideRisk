# Predicting Downside Risk in Quantum Computing Stocks

VQI Finance project comparing classical and quantum classifiers for predicting
whether a quantum computing stock falls at least 10% at any point in the next
10 trading days.

## About the project

This project tests whether we can predict sharp declines in quantum computing
stocks: IonQ (IONQ), Rigetti (RGTI), D-Wave (QBTS) and Quantum Computing Inc.
(QUBT). For each stock and trading day, we predict whether the stock will fall
at least 10% below that day's close at any point in the next 10 trading days.

Predictions draw on four kinds of information. These are market behavior,
company financials, announcements and technical milestones, and broader
economic conditions. The finance team builds and scores the company dataset.
The technical team builds the pipeline, models, and testing framework.

We compare classical machine learning models with quantum classifiers built
in Qiskit, using the same data and the same tests. Our main quantum model is
a quantum kernel SVM (QSVC), compared head to head with a classical SVM that
uses an RBF kernel, so the only thing that changes is the kernel. Whether
quantum methods add value is a research question, not an assumption.

As an extension, we will study whether declines in quantum stocks spill over
into related sectors like semiconductors, AI, and cloud computing.

## Project status

What runs today:

- `classical_baseline_demo.ipynb`: the first classical baseline on IonQ, with
  logistic regression, a decision tree, a random forest and an RBF-kernel SVM.
- `experiments/`: model, data and feature tests on all four stocks, using
  5 walk-forward test periods (Sep 2023 to Oct 2026). Results are in
  `experiments/README.md`. The short version: no model on price features
  alone beats ranking days by 20-day volatility, and adding market and macro
  features (SPY, SMH, IWO, HYG, VIX, 10-year yield) is the first change that
  beat it in all 5 periods. The experiments also include an RBF-kernel SVM,
  the classical twin of the quantum kernel model.
- `src/classical.py` and `src/quantum.py`: the classical models and the
  quantum kernel SVM (QSVC), each runnable on its own with made-up data
  (`python3 src/quantum.py`).

What's planned:

- The rest of the `src/` pipeline (`data.py`, `prepare.py`, `evaluate.py`)
  and `run.py`. These files currently describe what each step needs to do.
  The code in `experiments/common.py` is the starting point.
- Running the QSVC on the real data, on 4 features (`vol_20d`, `vol_60d`,
  `ret_60d`, `hyg_ret_20d`), on a simulator first.

## How we score models

Every model, classical and quantum, is tested on the same walk-forward
periods and compared against ranking days by 20-day volatility alone.

| Metric | What it tells us |
|---|---|
| ROC AUC | How well a model ranks decline days above normal days. Main score. |
| Time periods beating the baseline (out of 5) | Whether a win holds up over time |
| PR-AUC | How well it finds decline days specifically |
| Recall in the riskiest 20% of days | Share of real declines caught if we flag the top fifth |

## Setup

```
git clone https://github.com/lgotts5/VQIfinanceQuantumDownsideRisk.git
cd VQIfinanceQuantumDownsideRisk
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

To run the experiments:

```
python experiments/download_data.py
python experiments/01_model_comparison.py
python experiments/02_more_data.py
python experiments/03_feature_groups.py
```

## Project layout

| File | Purpose |
|---|---|
| `config.yaml` | Tickers, threshold, horizon, dates. All team decisions live here. |
| `classical_baseline_demo.ipynb` | First classical baseline on IonQ |
| `experiments/` | Prototypes: quick tests of models, data and features |
| `notebooks/` | Notebooks the team has been learning from, like the IBM QML course |
| `src/README.md` | How to move working code from `experiments/` into `src/` and stay consistent |
| `src/data.py` | Pulls prices and macro data, loads the business Excel sheet (planned) |
| `src/prepare.py` | Builds the decline labels and model features (planned) |
| `src/evaluate.py` | Walk-forward splits, metrics, quick charts (planned) |
| `src/classical.py` | Classical models, including the RBF-kernel SVM |
| `src/quantum.py` | Quantum kernel SVM (QSVC), with a VQC as a possible later step |
| `run.py` | Runs the pipeline end to end (planned) |

The finance team's spreadsheet goes in `data/business/business_data.xlsx`.

## Team rules

1. Never commit directly to `main`. Make a branch, push it, open a pull request.
2. Never commit API keys or large data files.
3. Every model uses the same splits and the same evaluation code. This keeps
   the classical vs quantum comparison fair.
4. Features may only use information public on or before the forecast date.
