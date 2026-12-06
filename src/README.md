# src: the final pipeline

`experiments/` is where we try ideas quickly. Each script hardcodes its own
settings and runs on its own. `src/` is the clean, final version of what
worked: one pipeline (data, features, models, evaluation) that reads every
decision from `config.yaml`. The final classical vs quantum comparison runs
through `src/`, and `experiments/` stays as the record of what we tried and why.

`classical.py` and `quantum.py` already have working models that run on
made-up data. The other files currently describe what each step needs to do.
Most of that code already exists in `experiments/common.py`, so start there.

## What to move from experiments/

| `src/` file | Copy from `experiments/` | Change when moving |
|---|---|---|
| `data.py` | `download_data.py`, `load_market()` | Read tickers, benchmarks and dates from `config.yaml` |
| `prepare.py` | `build()`, `build_group()`, the feature lists (`BASE`, `PRICE`, `MARKET`, `EARN`) | Read the label settings from `config.yaml` |
| `evaluate.py` | `walk_forward()`, `purge()`, `train_before()`, the `vol_20d` baseline | Read the number of periods and the horizon from `config.yaml`, and add the 4 metrics |
| `classical.py` | Already has working models. Add the other models from `all_models()` if needed | Replace `demo_data()` with the real feature table |
| `quantum.py` | Already has the QSVC | Read the 4 feature names from `config.yaml` and replace `demo_data()` |

## Settings to read from config.yaml, never hardcode

The experiments hardcode these. In `src/` they should all come from `config.yaml`.

| Setting | In experiments | In config.yaml |
|---|---|---|
| Tickers | `QUANTUM` dict in `common.py` | `tickers` |
| Label | `horizon=10, drop=0.10`, any point | `label.horizon_days`, `label.drop_threshold`, `label.rule` |
| Number of test periods | `walk_forward(n_folds=5)` | `evaluation.n_splits` |
| Quantum features | Listed in `experiments/README.md` | `evaluation.quantum_feature_names` |
| Random seed | `SEED = 42` | Add a `seed` key |

Two places where the experiments and the config don't match yet. Decide
these before building `src/`:

1. **Start dates.** The experiments start each stock after its SPAC merger
   or listing (IONQ 2021-10-01, RGTI 2022-03-02, QBTS 2022-08-08, QUBT
   2021-07-15), so flat pre-merger prices stay out. The config has one
   `start_date` for every ticker. Add a start date per ticker to the config.
2. **Market data source.** The experiments pull HYG, VIX and the 10-year
   yield from Yahoo Finance (`HYG`, `^VIX`, `^TNX`). The config lists FRED
   series instead. Pick one so the features match what was tested.

## Staying consistent

1. Every decision goes into `config.yaml` first, then the code reads it.
2. Once `src/` runs, rerun one experiment through it and check that the AUCs
   match `experiments/README.md`.
3. New experiments should import from `src/` instead of copying code, so the
   two versions can't drift apart.
