# prepare.py
# Turns raw data into labels and features the models can use.
#
# See src/README.md for what to copy from experiments/ and which
# config.yaml settings to read.
#
# Start from experiments/common.py (build), which already builds the label
# and the price and market/macro features for all four stocks.
#
# What this file needs to do:
# 1. Build the label: 1 if a stock closes at least the threshold (10%) below
#    today's close at any point in the next horizon (10 trading days),
#    otherwise 0. Read both values and the rule from config.yaml.
#    Rows near the end, where the future isn't known yet, must be left blank.
# 2. Build tier 1 features (market only): recent returns, volatility,
#    volume changes, and drawdown from recent highs.
# 3. Build tier 3 features (external): SPY, SMH, IWO, HYG, VIX and 10-year
#    yield changes. These were the first features to beat the vol_20d
#    baseline in all 5 walk-forward periods, so build them before tier 2.
# 4. Build tier 2 features (company): cash runway, revenue growth, and
#    event scores from the business sheet. The current event sheet only
#    covers 2025 to 2026, so it needs earlier years before it can be a feature.
# 5. Combine everything into one table with one row per (date, ticker).
#
# Key rule: a feature on date t may only use information public on or before t.
# Financials count from their filing date, not the quarter end. An announcement
# released after the close counts toward the next trading day.
#
# Suggested functions: make_labels, make_market_features,
# make_company_features, make_external_features, build_dataset
