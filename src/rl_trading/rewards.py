"""Reward functions for the trading agent.

These are cleaned-up versions of the four variants explored in the original
notebooks. Each has signature ``reward(env_state) -> float`` where
``env_state`` is the :class:`~rl_trading.environment.StepContext` produced
by the environment after executing an action. Comparing agents trained
under different rewards (same data, same seeds) is the core experiment of
this project: the reward design, not the network, dominates behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StepContext:
    """Everything a reward function may condition on for one step.

    Attributes
    ----------
    portfolio_value : float
        Mark-to-market value after the step.
    prev_portfolio_value : float
        Value before the step.
    realized_pnl : float
        Profit realised by sells this step (vs. average purchase price).
    transaction_cost : float
        Cost paid for trades this step.
    return_history : np.ndarray
        Step returns of the portfolio up to and including this step.
    """

    portfolio_value: float
    prev_portfolio_value: float
    realized_pnl: float
    transaction_cost: float
    return_history: np.ndarray


def mark_to_market(ctx: StepContext) -> float:
    """Reward 1: one-step mark-to-market PnL (dense, myopic).

    Original notebooks: price change times quantity for every position.
    Dense signal that speeds up learning but encourages chasing noise.
    """
    return ctx.portfolio_value - ctx.prev_portfolio_value


def realized_profit(ctx: StepContext) -> float:
    """Reward 2: profit realised on sells vs. average purchase price.

    Sparse: zero until the agent closes a position. Mirrors how a
    discretionary trader books PnL, but the sparsity slows learning and
    rewards never selling losers (disposition effect baked into the agent).
    """
    return ctx.realized_pnl


def log_return(ctx: StepContext) -> float:
    """Reward 3: log portfolio return (scale-free version of reward 1).

    The original used the raw portfolio-value change; using log returns
    makes the reward independent of the initial budget and additive over
    time, which stabilises Q-value magnitudes.
    """
    if ctx.prev_portfolio_value <= 0 or ctx.portfolio_value <= 0:
        return -1.0
    return float(np.log(ctx.portfolio_value / ctx.prev_portfolio_value))


def risk_adjusted(
    ctx: StepContext,
    cost_weight: float = 1.0,
    risk_weight: float = 0.1,
    window: int = 30,
) -> float:
    """Reward 4: PnL net of transaction costs and a volatility penalty.

    Cleaned-up version of the original "Sharpe penalty" reward (which mixed
    units and computed the std of a scalar). Here: step PnL minus explicit
    transaction costs minus a penalty proportional to recent portfolio
    volatility, a mean-variance shaping of the objective.
    """
    pnl = ctx.portfolio_value - ctx.prev_portfolio_value
    recent = ctx.return_history[-window:]
    vol_penalty = float(np.std(recent)) * ctx.prev_portfolio_value if len(recent) > 1 else 0.0
    return pnl - cost_weight * ctx.transaction_cost - risk_weight * vol_penalty


REWARD_FUNCTIONS = {
    "mark_to_market": mark_to_market,
    "realized_profit": realized_profit,
    "log_return": log_return,
    "risk_adjusted": risk_adjusted,
}
