"""Unit tests for ClosedLoopDecisionModel."""

import math
import unittest

from decision_model import ClosedLoopDecisionModel, sigmoid


class TestClosedLoopDecisionModel(unittest.TestCase):
    """Tests covering inference, closed-loop learning, determinism, and validation."""

    def test_ambiguous_half_case_one_correction_shift(self) -> None:
        model = ClosedLoopDecisionModel()
        before = model.decide(0.5, 0.5, 0.5)
        self.assertEqual(before.action, "reply_now")
        self.assertAlmostEqual(before.probability, sigmoid(-0.16), places=12)
        self.assertAlmostEqual(before.probability, 0.4600851150, places=6)

        update = model.learn("check_memory")
        self.assertTrue(update.updated)
        self.assertEqual(update.predicted_action, "reply_now")
        self.assertEqual(update.correct_action, "check_memory")

        after = model.decide(0.5, 0.5, 0.5)
        self.assertEqual(after.action, "check_memory")
        self.assertAlmostEqual(after.probability, update.new_probability, places=12)
        self.assertAlmostEqual(after.probability, 0.5774774656, places=6)

    def test_no_weight_update_when_prediction_matches(self) -> None:
        model = ClosedLoopDecisionModel()
        initial_weights = dict(model.weights)
        initial_bias = model.bias

        decision = model.decide(0.1, 0.9, 0.1)
        self.assertEqual(decision.action, "check_memory")

        update = model.learn("check_memory")
        self.assertFalse(update.updated)
        self.assertEqual(update.error, 0.0)
        self.assertEqual(model.weights, initial_weights)
        self.assertEqual(model.bias, initial_bias)
        self.assertEqual(model.total_updates, 0)

    def test_deterministic_behavior(self) -> None:
        sequence = [
            ((0.5, 0.5, 0.5), "check_memory"),
            ((0.8, 0.2, 0.9), "reply_now"),
            ((0.2, 0.85, 0.1), "check_memory"),
            ((0.6, 0.6, 0.4), "check_memory"),
        ]
        m1 = ClosedLoopDecisionModel()
        m2 = ClosedLoopDecisionModel()

        for inputs, label in sequence:
            d1 = m1.decide(*inputs)
            d2 = m2.decide(*inputs)
            self.assertEqual(d1, d2)
            u1 = m1.learn(label)
            u2 = m2.learn(label)
            self.assertEqual(u1, u2)

        self.assertEqual(m1.snapshot(), m2.snapshot())

    def test_extreme_inputs_behavior(self) -> None:
        model = ClosedLoopDecisionModel()
        urgent_seen = model.decide(1.0, 0.0, 1.0)
        self.assertEqual(urgent_seen.action, "reply_now")
        self.assertLess(urgent_seen.check_memory_probability, 0.25)

        memory_heavy = model.decide(0.0, 1.0, 0.0)
        self.assertEqual(memory_heavy.action, "check_memory")
        self.assertGreater(memory_heavy.check_memory_probability, 0.70)

    def test_probabilities_sum_to_one_and_match_sigmoid(self) -> None:
        model = ClosedLoopDecisionModel()
        for seen, mem, urg in [(0.0, 0.0, 0.0), (0.3, 0.7, 0.2), (0.9, 0.4, 0.8)]:
            decision = model.predict(seen, mem, urg)
            self.assertAlmostEqual(
                decision.reply_now_probability + decision.check_memory_probability,
                1.0,
                places=12,
            )
            self.assertAlmostEqual(decision.probability, sigmoid(decision.logit), places=12)

    def test_input_validation_bounds_and_types(self) -> None:
        model = ClosedLoopDecisionModel()
        for bad_val in (-0.01, 1.01, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                model.decide(bad_val, 0.5, 0.5)
        for bad_type in (True, "0.5", None):
            with self.assertRaises(TypeError):
                model.decide(0.5, bad_type, 0.5)  # type: ignore[arg-type]

        model.decide(0.5, 0.5, 0.5)
        with self.assertRaises(ValueError):
            model.learn("invalid_action")

    def test_learn_before_decide_raises(self) -> None:
        model = ClosedLoopDecisionModel()
        with self.assertRaises(RuntimeError):
            model.learn("reply_now")

    def test_predict_is_non_mutating(self) -> None:
        model = ClosedLoopDecisionModel()
        first = model.decide(0.5, 0.5, 0.5)
        _ = model.predict(0.9, 0.1, 0.9)
        self.assertEqual(model.total_decisions, 1)

        update = model.learn("check_memory")
        self.assertTrue(update.updated)
        self.assertAlmostEqual(update.previous_probability, first.probability, places=12)

    def test_reverse_correction_toward_reply_now(self) -> None:
        model = ClosedLoopDecisionModel()
        before = model.decide(0.2, 0.8, 0.3)
        self.assertEqual(before.action, "check_memory")

        update = model.learn("reply_now")
        self.assertTrue(update.updated)
        self.assertLess(update.new_probability, before.probability)
        self.assertTrue(math.isfinite(update.new_probability))


if __name__ == "__main__":
    unittest.main(verbosity=2)
