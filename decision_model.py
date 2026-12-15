"""Closed-loop binary decision model in pure Python.

Chooses between ``reply_now`` and ``check_memory`` from three normalized
inputs (``what_is_seen``, ``memory_needed``, ``urgency``) using a weighted sum
plus bias followed by a logistic sigmoid, and updates weights when
``learn(correct_action)`` observes a prediction mismatch.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple


VALID_ACTIONS = ("reply_now", "check_memory")
FEATURE_NAMES = ("what_is_seen", "memory_needed", "urgency")

DEFAULT_WEIGHTS: Dict[str, float] = {
    "what_is_seen": -0.6,
    "memory_needed": 1.2,
    "urgency": -0.6,
}
DEFAULT_BIAS: float = -0.16
DEFAULT_LEARNING_RATE: float = 0.5


def sigmoid(z: float) -> float:
    """Compute the numerically stable logistic sigmoid of ``z``."""
    if z >= 0.0:
        exp_neg = math.exp(-z)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(z)
    return exp_pos / (1.0 + exp_pos)


def _validate_unit_interval(name: str, value: float) -> float:
    """Validate that a feature value is finite and within [0.0, 1.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a float in [0.0, 1.0], got {type(value).__name__}")
    val = float(value)
    if math.isnan(val) or math.isinf(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be between 0.0 and 1.0 inclusive, got {value!r}")
    return val


def _validate_action(action: str) -> str:
    """Validate that ``action`` is one of ``VALID_ACTIONS``."""
    if action not in VALID_ACTIONS:
        raise ValueError(f"action must be one of {VALID_ACTIONS}, got {action!r}")
    return action


@dataclass(frozen=True)
class Decision:
    """Result of a single forward pass of the decision model."""

    action: str
    probability: float
    reply_now_probability: float
    check_memory_probability: float
    logit: float
    inputs: Tuple[float, float, float]


@dataclass(frozen=True)
class LearningUpdate:
    """Outcome of a closed-loop ``learn(correct_action)`` call."""

    updated: bool
    predicted_action: str
    correct_action: str
    error: float
    previous_probability: float
    new_probability: float


class ClosedLoopDecisionModel:
    """Online logistic decision model that adapts from corrective feedback.

    A forward pass computes:
        logit = w_seen * what_is_seen + w_memory * memory_needed + w_urgency * urgency + bias
        p = sigmoid(logit)

    ``p`` represents the probability of ``check_memory``. When ``p >= threshold``
    (default 0.5), the model chooses ``check_memory``; otherwise ``reply_now``.
    Calling ``learn(correct_action)`` compares the most recent decision against
    ``correct_action`` and applies a gradient update only when they mismatch.
    """

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        bias: float = DEFAULT_BIAS,
        learning_rate: float = DEFAULT_LEARNING_RATE,
        threshold: float = 0.5,
    ) -> None:
        if learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {learning_rate!r}")
        if not (0.0 < threshold < 1.0):
            raise ValueError(f"threshold must be in (0.0, 1.0), got {threshold!r}")

        initial_weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
        missing = [name for name in FEATURE_NAMES if name not in initial_weights]
        if missing:
            raise ValueError(f"Missing feature weights for: {missing}")

        self.weights: Dict[str, float] = {
            name: float(initial_weights[name]) for name in FEATURE_NAMES
        }
        self.bias: float = float(bias)
        self.learning_rate: float = float(learning_rate)
        self.threshold: float = float(threshold)

        self._last_decision: Optional[Decision] = None
        self.total_decisions: int = 0
        self.total_updates: int = 0

    def _forward(
        self, what_is_seen: float, memory_needed: float, urgency: float
    ) -> Decision:
        seen = _validate_unit_interval("what_is_seen", what_is_seen)
        memory = _validate_unit_interval("memory_needed", memory_needed)
        urg = _validate_unit_interval("urgency", urgency)

        logit = (
            self.weights["what_is_seen"] * seen
            + self.weights["memory_needed"] * memory
            + self.weights["urgency"] * urg
            + self.bias
        )
        prob_check = sigmoid(logit)
        prob_reply = 1.0 - prob_check
        action = "check_memory" if prob_check >= self.threshold else "reply_now"

        return Decision(
            action=action,
            probability=prob_check,
            reply_now_probability=prob_reply,
            check_memory_probability=prob_check,
            logit=logit,
            inputs=(seen, memory, urg),
        )

    def predict(
        self, what_is_seen: float, memory_needed: float, urgency: float
    ) -> Decision:
        """Evaluate inputs without mutating decision history or counters."""
        return self._forward(what_is_seen, memory_needed, urgency)

    def decide(
        self, what_is_seen: float, memory_needed: float, urgency: float
    ) -> Decision:
        """Choose an action and record it as the latest closed-loop state."""
        decision = self._forward(what_is_seen, memory_needed, urgency)
        self._last_decision = decision
        self.total_decisions += 1
        return decision

    def learn(self, correct_action: str) -> LearningUpdate:
        """Update weights and bias if the last decision mismatched ``correct_action``."""
        target_action = _validate_action(correct_action)
        if self._last_decision is None:
            raise RuntimeError("Cannot call learn() before decide() has been called.")

        last = self._last_decision
        if last.action == target_action:
            return LearningUpdate(
                updated=False,
                predicted_action=last.action,
                correct_action=target_action,
                error=0.0,
                previous_probability=last.probability,
                new_probability=last.probability,
            )

        target = 1.0 if target_action == "check_memory" else 0.0
        error = target - last.probability
        seen, memory, urg = last.inputs

        self.weights["what_is_seen"] += self.learning_rate * error * seen
        self.weights["memory_needed"] += self.learning_rate * error * memory
        self.weights["urgency"] += self.learning_rate * error * urg
        self.bias += self.learning_rate * error
        self.total_updates += 1

        re_evaluated = self._forward(seen, memory, urg)
        return LearningUpdate(
            updated=True,
            predicted_action=last.action,
            correct_action=target_action,
            error=error,
            previous_probability=last.probability,
            new_probability=re_evaluated.probability,
        )

    def snapshot(self) -> Dict[str, object]:
        """Return a JSON-serializable snapshot of current parameters and counters."""
        return {
            "weights": dict(self.weights),
            "bias": self.bias,
            "learning_rate": self.learning_rate,
            "threshold": self.threshold,
            "total_decisions": self.total_decisions,
            "total_updates": self.total_updates,
        }
