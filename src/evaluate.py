# evaluate.py
# Shared testing code. Every model, classical and quantum, goes through
#
# See src/README.md for what to copy from experiments/ and which
# config.yaml settings to read.
# this exact file so the comparison stays fair.
#
# Start from experiments/common.py (walk_forward, purge, train_before).
#
# What this file needs to do:
# 1. Create 5 walk-forward test periods: train on all earlier dates,
#    test on the next period.
# 2. Purge the gap between train and test. Drop each stock's last
#    horizon (10 trading days) of training rows before each test period,
#    since their labels look into the test period.
# 3. Train a model on each period and record its predicted scores.
# 4. Score each period on:
#    - ROC AUC (main score)
#    - whether it beats the vol_20d baseline (ranking days by 20-day
#      volatility with no model), counted out of 5 periods
#    - PR-AUC
#    - recall in the riskiest 20% of days
#    Don't use plain accuracy. It can look fine while missing most declines.
# 5. Break results down by company and by time period.
# 6. Record training time so classical and quantum effort can be compared.
# 7. Make quick charts of predicted risk over time with actual
#    declines marked.
#
# Suggested functions: walk_forward_splits, score, run_model, plot_forecasts
