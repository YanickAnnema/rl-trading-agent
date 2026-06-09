"""Technical-indicator feature engineering for the trading environment.

All functions operate on a price series (pd.Series of closes) and return
aligned series. The original project additionally used Google Trends
search volume via ``pytrends``; see :func:`load_google_trends`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder).

    Parameters
    ----------
    close : pd.Series
        Close prices.
    window : int
        Lookback period (default 14, the conventional choice).

    Returns
    -------
    pd.Series
        RSI in [0, 100]; NaN for the first ``window`` observations.
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}.")
    delta = close.diff()
    gains = delta.clip(lower=0.0).rolling(window).mean()
    losses = (-delta.clip(upper=0.0)).rolling(window).mean()
    rs = gains / losses
    return (100.0 - 100.0 / (1.0 + rs)).rename("rsi")


def rolling_volatility(close: pd.Series, window: int = 30) -> pd.Series:
    """Rolling standard deviation of log returns (per-step, not annualised)."""
    return np.log(close).diff().rolling(window).std().rename("volatility")


def macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series]:
    """Moving Average Convergence/Divergence and its signal line.

    Returns
    -------
    (macd_line, signal_line) : tuple[pd.Series, pd.Series]
    """
    if not fast < slow:
        raise ValueError(f"fast ({fast}) must be < slow ({slow}).")
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = (ema_fast - ema_slow).rename("macd")
    signal_line = macd_line.ewm(span=signal, adjust=False).mean().rename("macd_signal")
    return macd_line, signal_line


def build_feature_frame(
    prices: pd.DataFrame,
    rsi_window: int = 14,
    vol_window: int = 30,
) -> pd.DataFrame:
    """Assemble the per-asset feature matrix used as the agent's observation.

    Parameters
    ----------
    prices : pd.DataFrame
        One column of close prices per asset, datetime-indexed.
    rsi_window, vol_window : int
        Indicator lookbacks.

    Returns
    -------
    pd.DataFrame
        Columns ``<asset>_<feature>`` for features (rsi, volatility, macd,
        macd_signal, return). Leading NaN rows (warm-up) are dropped.
    """
    frames = {}
    for asset in prices.columns:
        close = prices[asset]
        macd_line, signal_line = macd(close)
        frames[f"{asset}_rsi"] = rsi(close, rsi_window) / 100.0  # scale to [0,1]
        frames[f"{asset}_volatility"] = rolling_volatility(close, vol_window)
        frames[f"{asset}_macd"] = macd_line / close  # scale-free
        frames[f"{asset}_macd_signal"] = signal_line / close
        frames[f"{asset}_return"] = close.pct_change()
    return pd.DataFrame(frames).dropna()


def load_prices_yfinance(
    tickers: list[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """Download adjusted close prices with yfinance (optional dependency)."""
    import yfinance as yf  # local import: not needed for offline use

    data = yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]
    return data if isinstance(data, pd.DataFrame) else data.to_frame(tickers[0])


def load_google_trends(keyword: str, start: str, end: str) -> pd.Series:
    """Google Trends search interest via pytrends (optional dependency).

    Note: Trends data is weekly for long ranges and subject to sampling
    noise; treat it as a slow-moving sentiment proxy, not a daily signal.
    """
    from pytrends.request import TrendReq  # local import

    pytrends = TrendReq(hl="en-US", tz=360)
    pytrends.build_payload([keyword], timeframe=f"{start} {end}")
    interest = pytrends.interest_over_time()
    return interest[keyword]
