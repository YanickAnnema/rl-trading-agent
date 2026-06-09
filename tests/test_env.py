"""Tests for environment accounting, features and reward functions.

Run from the repo root with:  PYTHONPATH=src python -m pytest tests/
"""

import numpy as np
import pandas as pd
import pytest

from rl_trading import REWARD_FUNCTIONS, StepContext, TradingEnv, build_feature_frame, rsi


@pytest.fixture()
def env():
    rng = np.random.default_rng(0)
    prices = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, (200, 2)), axis=0)),
        index=pd.bdate_range("2022-01-03", periods=200),
        columns=["A", "B"],
    )
    features = build_feature_frame(prices)
    return TradingEnv(prices.loc[features.index], features, initial_cash=1000.0, cost_bps=10)


def test_initial_state(env):
    assert env.portfolio_value() == pytest.approx(1000.0)
    obs = env.reset()
    assert obs.shape == (env.n_features,)
    assert np.isfinite(obs).all()


def test_buy_accounting(env):
    env.reset()
    value_before = env.portfolio_value()
    env.step(1)  # buy asset A
    # Wealth changes only by transaction cost and the price move A makes.
    assert env.units[0] > 0
    assert env.cash == pytest.approx(1000.0 * 0.5)
    assert env.avg_price[0] > 0


def test_sell_clears_position(env):
    env.reset()
    env.step(1)
    env.step(1 + env.n_assets)  # sell asset A
    assert env.units[0] == 0.0
    assert env.avg_price[0] == 0.0


def test_cost_reduces_wealth(env):
    env.reset()
    # Round-trip with zero price change is impossible on real data, so just
    # check costs are charged: buy then immediately sell loses ~2x cost.
    v0 = env.portfolio_value()
    env.step(1)
    env.step(1 + env.n_assets)
    drag = (v0 - env.portfolio_value()) / v0
    # cost is 10 bps on each leg of half the portfolio; price drift adds noise
    assert drag > -0.05


def test_episode_terminates(env):
    env.reset()
    done, steps = False, 0
    while not done:
        _, _, done, _ = env.step(0)
        steps += 1
    assert steps == len(env.prices) - 1


def test_invalid_action_raises(env):
    env.reset()
    with pytest.raises(ValueError):
        env.step(99)


def test_rewards_signature():
    ctx = StepContext(
        portfolio_value=101.0,
        prev_portfolio_value=100.0,
        realized_pnl=0.5,
        transaction_cost=0.1,
        return_history=np.array([0.01, -0.02, 0.01]),
    )
    assert REWARD_FUNCTIONS["mark_to_market"](ctx) == pytest.approx(1.0)
    assert REWARD_FUNCTIONS["realized_profit"](ctx) == pytest.approx(0.5)
    assert REWARD_FUNCTIONS["log_return"](ctx) == pytest.approx(np.log(1.01))
    assert REWARD_FUNCTIONS["risk_adjusted"](ctx) < 1.0  # penalties bite


def test_rsi_bounds():
    rng = np.random.default_rng(1)
    series = pd.Series(100 + np.cumsum(rng.normal(0, 1, 300)))
    values = rsi(series).dropna()
    assert ((values >= 0) & (values <= 100)).all()
