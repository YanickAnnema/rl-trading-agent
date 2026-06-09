"""Multi-asset trading environment with explicit portfolio accounting.

Redesigned from the original notebooks, which enumerated every possible
(buy/sell, quantity) pair into thousands of actions and re-built the action
space each step. Here the action space is fixed and small:

    0                  : hold everything
    1 .. n             : invest a fixed fraction of cash in asset i
    n+1 .. 2n          : liquidate the position in asset i

Observations are the technical features plus normalised holdings and cash.
Transaction costs are charged in basis points on traded notional.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .rewards import REWARD_FUNCTIONS, StepContext


class TradingEnv:
    """Gym-style episodic environment over a historical price window.

    Parameters
    ----------
    prices : pd.DataFrame
        Close prices, one column per asset, aligned with ``features``.
    features : pd.DataFrame
        Observation features (see ``build_feature_frame``); must share the
        index of ``prices``.
    initial_cash : float
        Starting budget.
    buy_fraction : float
        Fraction of available cash deployed on a buy action.
    cost_bps : float
        Proportional transaction cost in basis points of traded notional.
    reward : str
        Key into :data:`rl_trading.rewards.REWARD_FUNCTIONS`.

    Notes
    -----
    The environment is deterministic given the data: all stochasticity
    comes from the agent's exploration. Episodes run over the full window.
    """

    def __init__(
        self,
        prices: pd.DataFrame,
        features: pd.DataFrame,
        initial_cash: float = 10_000.0,
        buy_fraction: float = 0.5,
        cost_bps: float = 10.0,
        reward: str = "log_return",
    ) -> None:
        if reward not in REWARD_FUNCTIONS:
            raise ValueError(f"Unknown reward '{reward}'. Choose from {list(REWARD_FUNCTIONS)}.")
        if not 0.0 < buy_fraction <= 1.0:
            raise ValueError(f"buy_fraction must be in (0, 1], got {buy_fraction}.")
        if initial_cash <= 0:
            raise ValueError("initial_cash must be positive.")
        common = features.index.intersection(prices.index)
        if len(common) < 2:
            raise ValueError("prices and features share fewer than 2 timestamps.")
        self.prices = prices.loc[common]
        self.features = features.loc[common]
        self.assets = list(prices.columns)
        self.n_assets = len(self.assets)
        self.initial_cash = float(initial_cash)
        self.buy_fraction = float(buy_fraction)
        self.cost_rate = cost_bps / 10_000.0
        self.reward_fn = REWARD_FUNCTIONS[reward]
        self.action_names = (
            ["hold"]
            + [f"buy_{a}" for a in self.assets]
            + [f"sell_{a}" for a in self.assets]
        )
        self.n_actions = len(self.action_names)
        self.n_features = self.features.shape[1] + 2 * self.n_assets + 1
        self.reset()

    # ------------------------------------------------------------------ #
    def reset(self) -> np.ndarray:
        """Start a new episode; returns the initial observation."""
        self.t = 0
        self.cash = self.initial_cash
        self.units = np.zeros(self.n_assets)
        self.avg_price = np.zeros(self.n_assets)
        self.value_history = [self.initial_cash]
        self.return_history: list[float] = []
        return self._observation()

    def _spot(self) -> np.ndarray:
        return self.prices.iloc[self.t].to_numpy(dtype=float)

    def portfolio_value(self) -> float:
        """Cash plus mark-to-market value of holdings."""
        return float(self.cash + self.units @ self._spot())

    def _observation(self) -> np.ndarray:
        spot = self._spot()
        value = self.portfolio_value()
        weights = (self.units * spot) / value
        unrealized = np.where(
            self.units > 0, spot / np.where(self.avg_price > 0, self.avg_price, 1.0) - 1.0, 0.0
        )
        return np.concatenate(
            [
                self.features.iloc[self.t].to_numpy(dtype=float),
                weights,
                unrealized,
                [self.cash / value],
            ]
        )

    # ------------------------------------------------------------------ #
    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        """Execute an action at time t against prices at time t.

        Returns ``(observation, reward, done, info)`` following the classic
        gym convention.
        """
        if not 0 <= action < self.n_actions:
            raise ValueError(f"action must be in [0, {self.n_actions}), got {action}.")
        prev_value = self.portfolio_value()
        spot = self._spot()
        realized, cost = 0.0, 0.0

        if 1 <= action <= self.n_assets:  # buy
            i = action - 1
            notional = self.cash * self.buy_fraction
            if notional > 0 and spot[i] > 0:
                cost = notional * self.cost_rate
                bought_units = (notional - cost) / spot[i]
                total_units = self.units[i] + bought_units
                # Update volume-weighted average purchase price.
                self.avg_price[i] = (
                    self.avg_price[i] * self.units[i] + spot[i] * bought_units
                ) / total_units
                self.units[i] = total_units
                self.cash -= notional
        elif action > self.n_assets:  # sell (liquidate)
            i = action - self.n_assets - 1
            if self.units[i] > 0:
                notional = self.units[i] * spot[i]
                cost = notional * self.cost_rate
                realized = (spot[i] - self.avg_price[i]) * self.units[i] - cost
                self.cash += notional - cost
                self.units[i] = 0.0
                self.avg_price[i] = 0.0

        # Advance time; positions are marked at the new prices.
        self.t += 1
        done = self.t >= len(self.prices) - 1
        value = self.portfolio_value()
        self.value_history.append(value)
        self.return_history.append(value / prev_value - 1.0)

        ctx = StepContext(
            portfolio_value=value,
            prev_portfolio_value=prev_value,
            realized_pnl=realized,
            transaction_cost=cost,
            return_history=np.asarray(self.return_history),
        )
        reward = float(self.reward_fn(ctx))
        return self._observation(), reward, done, {"portfolio_value": value}

    # ------------------------------------------------------------------ #
    def performance(self) -> dict[str, float]:
        """Episode performance metrics for backtesting comparisons."""
        values = np.asarray(self.value_history)
        returns = np.diff(values) / values[:-1]
        total_return = values[-1] / values[0] - 1.0
        sharpe = (
            float(np.mean(returns) / np.std(returns) * np.sqrt(252))
            if len(returns) > 1 and np.std(returns) > 0
            else 0.0
        )
        running_max = np.maximum.accumulate(values)
        max_drawdown = float(((values - running_max) / running_max).min())
        return {
            "total_return": float(total_return),
            "sharpe": sharpe,
            "max_drawdown": max_drawdown,
            "final_value": float(values[-1]),
        }
