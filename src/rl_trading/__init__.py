"""DQN trading agent with technical features and comparable reward designs."""

from .agent import DQNAgent, DQNConfig
from .environment import TradingEnv
from .features import build_feature_frame, load_prices_yfinance, macd, rolling_volatility, rsi
from .rewards import REWARD_FUNCTIONS, StepContext
from .train import buy_and_hold_benchmark, evaluate, train

__all__ = [
    "DQNAgent",
    "DQNConfig",
    "TradingEnv",
    "REWARD_FUNCTIONS",
    "StepContext",
    "build_feature_frame",
    "buy_and_hold_benchmark",
    "evaluate",
    "load_prices_yfinance",
    "macd",
    "rolling_volatility",
    "rsi",
    "train",
]
