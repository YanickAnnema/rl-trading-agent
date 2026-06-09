"""Deep Q-Network agent with replay buffer and target network.

The Q-network is a small two-layer MLP implemented in NumPy (manual
backprop, Adam). This removes the TensorFlow dependency of the original
notebooks, for state/action spaces of this size a framework adds nothing
but installation weight, while keeping the standard DQN machinery:
epsilon-greedy exploration, experience replay and a periodically synced
target network (Mnih et al., 2015).
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

import numpy as np


class MLP:
    """Two-hidden-layer ReLU MLP with mean-squared-error loss and Adam."""

    def __init__(self, n_in: int, n_out: int, hidden: int = 64, lr: float = 1e-3, seed: int = 0):
        rng = np.random.default_rng(seed)
        scale = lambda fan_in: np.sqrt(2.0 / fan_in)
        self.W = [
            rng.standard_normal((n_in, hidden)) * scale(n_in),
            rng.standard_normal((hidden, hidden)) * scale(hidden),
            rng.standard_normal((hidden, n_out)) * scale(hidden),
        ]
        self.b = [np.zeros(hidden), np.zeros(hidden), np.zeros(n_out)]
        self.lr = lr
        self._adam_m = [np.zeros_like(w) for w in self.W + self.b]
        self._adam_v = [np.zeros_like(w) for w in self.W + self.b]
        self._adam_t = 0

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Q-values for a batch of states, shape (batch, n_out)."""
        self._h1 = np.maximum(x @ self.W[0] + self.b[0], 0.0)
        self._h2 = np.maximum(self._h1 @ self.W[1] + self.b[1], 0.0)
        self._x = x
        return self._h2 @ self.W[2] + self.b[2]

    def train_step(self, x: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
        """One gradient step on masked MSE (only chosen actions contribute)."""
        out = self.forward(x)
        diff = (out - target) * mask
        loss = float((diff**2).sum() / mask.sum())
        g_out = 2.0 * diff / mask.sum()

        gW2 = self._h2.T @ g_out
        gb2 = g_out.sum(0)
        g_h2 = (g_out @ self.W[2].T) * (self._h2 > 0)
        gW1 = self._h1.T @ g_h2
        gb1 = g_h2.sum(0)
        g_h1 = (g_h2 @ self.W[1].T) * (self._h1 > 0)
        gW0 = self._x.T @ g_h1
        gb0 = g_h1.sum(0)

        self._adam([gW0, gW1, gW2, gb0, gb1, gb2])
        return loss

    def _adam(self, grads, beta1=0.9, beta2=0.999, eps=1e-8):
        self._adam_t += 1
        params = self.W + self.b
        for i, (p, g) in enumerate(zip(params, grads)):
            self._adam_m[i] = beta1 * self._adam_m[i] + (1 - beta1) * g
            self._adam_v[i] = beta2 * self._adam_v[i] + (1 - beta2) * g**2
            m_hat = self._adam_m[i] / (1 - beta1**self._adam_t)
            v_hat = self._adam_v[i] / (1 - beta2**self._adam_t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

    def copy_weights_from(self, other: "MLP") -> None:
        self.W = [w.copy() for w in other.W]
        self.b = [b.copy() for b in other.b]


@dataclass
class DQNConfig:
    """Hyperparameters; defaults follow the original notebooks where sane."""

    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    batch_size: int = 64
    memory_size: int = 10_000
    target_sync_every: int = 250
    hidden: int = 64
    lr: float = 1e-3
    seed: int = 0


class DQNAgent:
    """Tabular-free Q-learning over continuous observations.

    Parameters
    ----------
    n_features : int
        Observation dimensionality (``env.n_features``).
    n_actions : int
        Size of the discrete action space (``env.n_actions``).
    config : DQNConfig, optional
    """

    def __init__(self, n_features: int, n_actions: int, config: DQNConfig | None = None):
        self.cfg = config or DQNConfig()
        self.n_actions = n_actions
        self.online = MLP(n_features, n_actions, self.cfg.hidden, self.cfg.lr, self.cfg.seed)
        self.target = MLP(n_features, n_actions, self.cfg.hidden, self.cfg.lr, self.cfg.seed)
        self.target.copy_weights_from(self.online)
        self.memory: deque = deque(maxlen=self.cfg.memory_size)
        self.epsilon = self.cfg.epsilon_start
        self._steps = 0
        self._rng = random.Random(self.cfg.seed)

    def act(self, state: np.ndarray, greedy: bool = False) -> int:
        """Epsilon-greedy action selection (greedy=True for evaluation)."""
        if not greedy and self._rng.random() < self.epsilon:
            return self._rng.randrange(self.n_actions)
        q = self.online.forward(state[None, :])
        return int(np.argmax(q[0]))

    def remember(self, state, action, reward, next_state, done) -> None:
        """Store one transition in the replay buffer."""
        self.memory.append((state, action, reward, next_state, done))

    def learn(self) -> float | None:
        """One replay step; returns the TD loss (None if buffer too small)."""
        if len(self.memory) < self.cfg.batch_size:
            return None
        batch = self._rng.sample(list(self.memory), self.cfg.batch_size)
        states = np.array([b[0] for b in batch])
        actions = np.array([b[1] for b in batch])
        rewards = np.array([b[2] for b in batch])
        next_states = np.array([b[3] for b in batch])
        dones = np.array([b[4] for b in batch], dtype=float)

        q_next = self.target.forward(next_states).max(axis=1)
        td_target = rewards + self.cfg.gamma * q_next * (1.0 - dones)

        target_full = self.online.forward(states).copy()
        mask = np.zeros_like(target_full)
        mask[np.arange(len(batch)), actions] = 1.0
        target_full[np.arange(len(batch)), actions] = td_target

        loss = self.online.train_step(states, target_full, mask)

        self._steps += 1
        if self._steps % self.cfg.target_sync_every == 0:
            self.target.copy_weights_from(self.online)
        self.epsilon = max(self.epsilon * self.cfg.epsilon_decay, self.cfg.epsilon_min)
        return loss
