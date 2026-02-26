"""
Script to generate a sample stocks.csv file with realistic stock data.
Run this once if you don't have real data.
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']
start_date = datetime(2020, 1, 1)
end_date = datetime(2023, 12, 31)
dates = pd.date_range(start=start_date, end=end_date, freq='B')  # business days

# Realistic starting prices
start_prices = {
    'AAPL':  300.0,
    'MSFT':  160.0,
    'GOOGL': 1400.0,
    'AMZN':  1900.0,
    'TSLA':  130.0
}

# Annualized drift and volatility (realistic estimates)
params = {
    'AAPL':  {'mu': 0.25, 'sigma': 0.30},
    'MSFT':  {'mu': 0.28, 'sigma': 0.28},
    'GOOGL': {'mu': 0.22, 'sigma': 0.27},
    'AMZN':  {'mu': 0.20, 'sigma': 0.32},
    'TSLA':  {'mu': 0.40, 'sigma': 0.70},
}

rows = []
for ticker in tickers:
    price = start_prices[ticker]
    mu = params[ticker]['mu'] / 252
    sigma = params[ticker]['sigma'] / np.sqrt(252)
    for date in dates:
        open_price = price * (1 + np.random.normal(0, sigma * 0.5))
        daily_return = np.random.normal(mu, sigma)
        close_price = price * (1 + daily_return)
        high = max(open_price, close_price) * (1 + abs(np.random.normal(0, sigma * 0.3)))
        low = min(open_price, close_price) * (1 - abs(np.random.normal(0, sigma * 0.3)))
        volume = int(np.random.lognormal(np.log(5e7), 0.5))
        adj_close = close_price  # simplified
        rows.append({
            'Ticker': ticker,
            'Date': date.strftime('%Y-%m-%d'),
            'Open': round(open_price, 2),
            'High': round(high, 2),
            'Low': round(low, 2),
            'Close': round(close_price, 2),
            'Adj Close': round(adj_close, 2),
            'Volume': volume
        })
        price = close_price  # carry forward

df = pd.DataFrame(rows)
df.to_csv('stocks.csv', index=False)
print(f"Generated stocks.csv with {len(df)} rows for tickers: {tickers}")
