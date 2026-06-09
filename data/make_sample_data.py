"""Generate the synthetic price sample shipped with the repo.

Three correlated GBM paths loosely calibrated to large-cap tech equities
(15-35% annualised vol, mild positive drift). Synthetic data keeps the
repo reproducible without a market-data dependency; for real experiments
use ``rl_trading.features.load_prices_yfinance``.
"""

import numpy as np
import pandas as pd


def make_prices(n_days: int = 750, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mu = np.array([0.10, 0.12, 0.08]) / 252
    vol = np.array([0.20, 0.35, 0.15]) / np.sqrt(252)
    corr = np.array([[1.0, 0.5, 0.4], [0.5, 1.0, 0.3], [0.4, 0.3, 1.0]])
    chol = np.linalg.cholesky(corr)
    shocks = rng.standard_normal((n_days, 3)) @ chol.T
    log_returns = mu - 0.5 * vol**2 + vol * shocks
    prices = 100.0 * np.exp(np.cumsum(log_returns, axis=0))
    index = pd.bdate_range("2021-01-04", periods=n_days)
    return pd.DataFrame(prices, index=index, columns=["ASSET_A", "ASSET_B", "ASSET_C"])


if __name__ == "__main__":
    make_prices().rename_axis("date").to_csv("sample_prices.csv")
    print("Wrote sample_prices.csv")
