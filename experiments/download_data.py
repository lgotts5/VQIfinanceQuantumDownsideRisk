"""Download everything the experiments use into data/raw/experiments/ (ignored by git).

    python experiments/download_data.py
"""
import pandas as pd
import yfinance as yf

from common import DATA, END, MARKET_TICKERS, PEERS, QUANTUM


def closes(ticker, cols):
    raw = yf.download(ticker, start="2018-01-01", end=END, auto_adjust=True, progress=False)
    if raw.empty:
        raise RuntimeError(f"no data returned for {ticker}")
    if isinstance(raw.columns, pd.MultiIndex):      # newer yfinance versions
        raw.columns = raw.columns.get_level_values(0)
    df = raw[cols].dropna()
    df.index.name = "Date"
    return df


for folder in ["prices", "market", "earnings"]:
    (DATA / folder).mkdir(parents=True, exist_ok=True)

for t in [*QUANTUM, *PEERS]:
    df = closes(t, ["Close", "Volume"])
    df.to_csv(DATA / "prices" / f"{t}.csv")
    print(f"{t:5s} {len(df):5d} days from {df.index.min().date()}")

for t in MARKET_TICKERS:
    df = closes(t, ["Close"])
    df.to_csv(DATA / "market" / f"{t.strip('^')}.csv")
    print(f"{t:5s} {len(df):5d} days from {df.index.min().date()}")

for t in QUANTUM:
    ed = yf.Ticker(t).get_earnings_dates(limit=40)
    dates = pd.Series(sorted(pd.to_datetime(ed.index).tz_localize(None).normalize().unique()), name="date")
    dates.to_csv(DATA / "earnings" / f"{t}.csv", index=False)
    print(f"{t:5s} {len(dates):3d} earnings dates from {dates.min().date()}")
