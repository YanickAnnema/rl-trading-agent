"""Training and evaluation loops, plus a buy-and-hold benchmark."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .agent import DQNAgent, DQNConfig
from .environment import TradingEnv


def train(
    env: TradingEnv,
    agent: DQNAgent,
    n_episodes: int = 30,
    verbose: bool = False,
) -> pd.DataFrame:
    """Train an agent on the environment.

    Returns
    -------
    pd.DataFrame
        Per-episode total reward and performance metrics.
    """
    rows = []
    for episode in range(n_episodes):
        state = env.reset()
        done, total_reward = False, 0.0
        while not done:
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            agent.learn()
            state = next_state
            total_reward += reward
        metrics = env.performance()
        rows.append({"episode": episode, "total_reward": total_reward, **metrics})
        if verbose:
            print(
                f"episode {episode + 1}/{n_episodes} | reward {total_reward:9.4f} "
                f"| return {metrics['total_return']:+.2%} | eps {agent.epsilon:.3f}"
            )
    return pd.DataFrame(rows)


def evaluate(env: TradingEnv, agent: DQNAgent) -> dict[str, float]:
    """Run one greedy (no-exploration) episode and return its metrics."""
    state = env.reset()
    done = False
    while not done:
        state, _, done, _ = env.step(agent.act(state, greedy=True))
    return env.performance()


def buy_and_hold_benchmark(env: TradingEnv) -> dict[str, float]:
    """Equal-weight buy-and-hold over the same window and cost assumptions."""
    prices = env.prices
    rel = prices / prices.iloc[0]
    cost = env.cost_rate
    values = env.initial_cash * (1 - cost) * rel.mean(axis=1)
    returns = values.pct_change().dropna()
    running_max = values.cummax()
    return {
        "total_return": float(values.iloc[-1] / values.iloc[0] - 1.0),
        "sharpe": float(returns.mean() / returns.std() * np.sqrt(252)) if returns.std() > 0 else 0.0,
        "max_drawdown": float(((values - running_max) / running_max).min()),
        "final_value": float(values.iloc[-1]),
    }
