"""End-to-end demo: train DQN agents under two reward designs and compare
against buy-and-hold on the bundled synthetic data.

Run from the repo root:  PYTHONPATH=src python examples/demo.py
"""

import pandas as pd

from rl_trading import (
    DQNAgent,
    DQNConfig,
    TradingEnv,
    build_feature_frame,
    buy_and_hold_benchmark,
    evaluate,
    train,
)


def main() -> None:
    prices = pd.read_csv("data/sample_prices.csv", index_col="date", parse_dates=True)
    features = build_feature_frame(prices)
    prices = prices.loc[features.index]

    # Chronological split: train on the first 80%, evaluate on the rest.
    cut = int(len(prices) * 0.8)
    results = {}
    for reward in ("log_return", "risk_adjusted"):
        train_env = TradingEnv(prices.iloc[:cut], features.iloc[:cut], reward=reward)
        test_env = TradingEnv(prices.iloc[cut:], features.iloc[cut:], reward=reward)
        agent = DQNAgent(train_env.n_features, train_env.n_actions, DQNConfig(seed=3))
        train(train_env, agent, n_episodes=15, verbose=False)
        results[f"DQN ({reward})"] = evaluate(test_env, agent)

    results["Buy & hold"] = buy_and_hold_benchmark(
        TradingEnv(prices.iloc[cut:], features.iloc[cut:])
    )

    table = pd.DataFrame(results).T
    table["total_return"] = table["total_return"].map("{:+.2%}".format)
    table["max_drawdown"] = table["max_drawdown"].map("{:+.2%}".format)
    table["sharpe"] = table["sharpe"].map("{:.2f}".format)
    table["final_value"] = table["final_value"].map("{:,.0f}".format)
    print("\nOut-of-sample comparison (last 20% of the window):\n")
    print(table.to_string())


if __name__ == "__main__":
    main()
