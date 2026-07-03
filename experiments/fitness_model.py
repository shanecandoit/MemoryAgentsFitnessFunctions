from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FitnessBatch:
    features: np.ndarray
    value_targets: np.ndarray
    next_state_targets: np.ndarray


@dataclass
class FitnessMetrics:
    value_loss: float
    next_state_loss: float
    sample_count: int


class FitnessReplayBuffer:
    def __init__(self) -> None:
        self._features: list[np.ndarray] = []
        self._value_targets: list[np.ndarray] = []
        self._next_state_targets: list[np.ndarray] = []

    def add(self, batch: FitnessBatch) -> None:
        if batch.features.size == 0:
            return
        self._features.append(batch.features)
        self._value_targets.append(batch.value_targets)
        self._next_state_targets.append(batch.next_state_targets)

    def as_batch(self) -> FitnessBatch:
        if not self._features:
            empty = np.empty((0, 5), dtype=np.float64)
            return FitnessBatch(
                features=empty,
                value_targets=np.empty((0, 1), dtype=np.float64),
                next_state_targets=np.empty((0, 4), dtype=np.float64),
            )
        return FitnessBatch(
            features=np.vstack(self._features),
            value_targets=np.vstack(self._value_targets),
            next_state_targets=np.vstack(self._next_state_targets),
        )


class SimpleFitnessModel:
    """A tiny numpy MLP with a value head and next-state head."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0.0, 0.2, size=(input_dim, hidden_dim))
        self.b1 = np.zeros((1, hidden_dim), dtype=np.float64)
        self.w_value = rng.normal(0.0, 0.2, size=(hidden_dim, 1))
        self.b_value = np.zeros((1, 1), dtype=np.float64)
        self.w_next = rng.normal(0.0, 0.2, size=(hidden_dim, output_dim))
        self.b_next = np.zeros((1, output_dim), dtype=np.float64)

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hidden_linear = features @ self.w1 + self.b1
        hidden = np.tanh(hidden_linear)
        value_pred = hidden @ self.w_value + self.b_value
        next_state_pred = hidden @ self.w_next + self.b_next
        return value_pred, next_state_pred

    def train(
        self,
        batch: FitnessBatch,
        epochs: int,
        learning_rate: float,
        next_state_weight: float,
    ) -> FitnessMetrics:
        if batch.features.shape[0] == 0:
            return FitnessMetrics(value_loss=0.0, next_state_loss=0.0, sample_count=0)

        features = batch.features
        value_targets = batch.value_targets
        next_state_targets = batch.next_state_targets
        n = float(features.shape[0])

        for _ in range(epochs):
            hidden_linear = features @ self.w1 + self.b1
            hidden = np.tanh(hidden_linear)
            value_pred = hidden @ self.w_value + self.b_value
            next_state_pred = hidden @ self.w_next + self.b_next

            value_error = value_pred - value_targets
            next_state_error = next_state_pred - next_state_targets

            value_grad = (2.0 / n) * value_error
            next_state_grad = (2.0 / n) * next_state_error * next_state_weight

            grad_w_value = hidden.T @ value_grad
            grad_b_value = value_grad.sum(axis=0, keepdims=True)
            grad_w_next = hidden.T @ next_state_grad
            grad_b_next = next_state_grad.sum(axis=0, keepdims=True)

            hidden_grad = value_grad @ self.w_value.T + next_state_grad @ self.w_next.T
            hidden_linear_grad = hidden_grad * (1.0 - np.square(hidden))

            grad_w1 = features.T @ hidden_linear_grad
            grad_b1 = hidden_linear_grad.sum(axis=0, keepdims=True)

            self.w_value -= learning_rate * grad_w_value
            self.b_value -= learning_rate * grad_b_value
            self.w_next -= learning_rate * grad_w_next
            self.b_next -= learning_rate * grad_b_next
            self.w1 -= learning_rate * grad_w1
            self.b1 -= learning_rate * grad_b1

        value_pred, next_state_pred = self.predict(features)
        value_loss = float(np.mean(np.square(value_pred - value_targets)))
        next_state_loss = float(np.mean(np.square(next_state_pred - next_state_targets)))
        return FitnessMetrics(
            value_loss=value_loss,
            next_state_loss=next_state_loss,
            sample_count=batch.features.shape[0],
        )
