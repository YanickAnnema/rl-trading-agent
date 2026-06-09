# DQN Trading Agent: Reward Design Under Realistic Frictions

A Deep Q-Network trading agent over technical features (RSI, MACD, rolling
volatility, returns; optionally Google Trends search volume), built to
compare **four reward designs** on identical data. Refactored from the
original exploration notebooks into a tested package with a fixed action
space, explicit portfolio accounting and transaction costs.

## Problem

RL trading papers often report strong returns that evaporate under
realistic frictions. This project asks a narrower, answerable question:
holding the data, agent and costs fixed, how much does the *reward
function* alone change trading behaviour and out-of-sample performance?

## Methodology

- **Environment** (`environment.py`): multi-asset episodic env, fixed
  action space (hold / buy-fraction / liquidate per asset), 10 bps
  proportional costs, volume-weighted average purchase price tracking.
- **Agent** (`agent.py`): standard DQN (Mnih et al., 2015), replay
  buffer, target network, epsilon-greedy, with the Q-network as a NumPy
  MLP (manual backprop + Adam). No TensorFlow dependency.
- **Rewards** (`rewards.py`), cleaned up from the original notebooks:
  mark-to-market PnL, realized profit on sale, log portfolio return, and
  risk-adjusted PnL (costs + volatility penalty).
- **Evaluation** (`train.py`): chronological train/test split, greedy
  evaluation episode, equal-weight buy-and-hold benchmark; total return,
  annualised Sharpe, max drawdown.

## Key result (synthetic data, `examples/demo.py`)

| Strategy            | OOS return | Sharpe | Max DD |
|---------------------|-----------:|-------:|-------:|
| DQN (log_return)    |     +6.4%  |  0.90  | -5.3%  |
| DQN (risk_adjusted) |    +13.7%  |  1.77  | -5.0%  |
| Buy & hold          |    +32.5%  |  2.65  | -7.2%  |

The agent does **not** beat buy-and-hold out of sample on trending data.
That is the expected outcome with short training, transaction costs, and
no information edge in the features. The interesting result is the gap *between* rewards:
the risk-adjusted shaping roughly doubles Sharpe versus naive log-return
maximisation. Reward design dominates architecture at this scale.

## Usage

```bash
pip install -r requirements.txt
PYTHONPATH=src python examples/demo.py    # reward comparison vs buy & hold
PYTHONPATH=src python -m pytest tests/    # env accounting + feature tests
```

Real data: `load_prices_yfinance([...], start, end)` and
`load_google_trends(...)` (optional extras in requirements.txt).

## Limitations & future work

- Q-learning over a continuous state with a small MLP; no
  double/dueling DQN, no prioritised replay.
- Single greedy evaluation episode; no walk-forward retraining or
  multiple-seed confidence intervals.
- The synthetic GBM sample contains no exploitable signal by construction.
  Real-data experiments need careful leakage control (Trends data is
  revised retroactively).

## Economics & policy relevance

Algorithmic and increasingly RL-driven strategies now account for a large
share of equity volume, and their failure modes are a market-structure
concern: agents trained on similar data with similar objectives can herd,
amplifying flash-crash dynamics (the 2010 flash crash and the 2020
Treasury-market dislocation are canonical examples). The reward-design
result above has a policy reading: a private objective (raw PnL) and a
socially preferable one (risk-adjusted, cost-aware) produce materially
different trading behaviour from the *same* model. This supports the
supervisory focus on objective functions and kill-switch requirements (e.g. MiFID II
RTS 6 algo-trading controls, SEC Market Access Rule 15c3-5) rather than in
model internals alone.

## Provenance

This grew out of an MSc project on reinforcement learning in finance. The
indicator formulas and the four reward concepts come from that work; the
environment design, portfolio accounting, transaction costs, the NumPy
DQN, the reward-comparison experiment and the buy-and-hold benchmark were
built for this repo. The original training code did not run.

## References

- Mnih, V. et al. (2015). *Human-level control through deep reinforcement
  learning.* Nature 518.
- Kirilenko, A. et al. (2017). *The Flash Crash: High-Frequency Trading in
  an Electronic Market.* Journal of Finance 72(3).
