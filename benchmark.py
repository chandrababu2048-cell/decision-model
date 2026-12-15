"""Benchmark for ClosedLoopDecisionModel across 200 synthetic scenarios.

Generates:
- benchmark_results.json
- benchmark_results.md
- learning_curve.csv
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Dict, List, Tuple

from decision_model import ClosedLoopDecisionModel


SCENARIO_COUNT = 200
TOTAL_ROUNDS = 5
RANDOM_SEED = 42
PROBE_INPUTS = (0.5, 0.5, 0.5)


@dataclass(frozen=True)
class Scenario:
    """One synthetic evaluation scenario with a known ground-truth action."""

    scenario_id: int
    what_is_seen: float
    memory_needed: float
    urgency: float
    correct_action: str


def ground_truth_action(
    what_is_seen: float, memory_needed: float, urgency: float
) -> str:
    """Deterministic oracle policy defining the ground-truth action.

    Check memory when memory demand outweighs visible context and urgency.
    At the ambiguous (0.5, 0.5, 0.5) point, oracle_score = +0.40 -> check_memory.
    """
    oracle_score = (
        2.4 * memory_needed - 1.2 * what_is_seen - 0.9 * urgency + 0.25
    )
    return "check_memory" if oracle_score >= 0.0 else "reply_now"


def generate_scenarios(
    count: int = SCENARIO_COUNT, seed: int = RANDOM_SEED
) -> List[Scenario]:
    """Generate ``count`` deterministic synthetic scenarios in [0.0, 1.0]^3."""
    rng = random.Random(seed)
    scenarios: List[Scenario] = []
    for idx in range(1, count + 1):
        seen = round(rng.uniform(0.0, 1.0), 4)
        memory = round(rng.uniform(0.0, 1.0), 4)
        urgency = round(rng.uniform(0.0, 1.0), 4)
        action = ground_truth_action(seen, memory, urgency)
        scenarios.append(
            Scenario(
                scenario_id=idx,
                what_is_seen=seen,
                memory_needed=memory,
                urgency=urgency,
                correct_action=action,
            )
        )
    return scenarios


def evaluate_accuracy(
    model: ClosedLoopDecisionModel, scenarios: List[Scenario]
) -> Tuple[float, int]:
    """Evaluate model accuracy without mutating weights or decision counters."""
    correct = 0
    for sc in scenarios:
        pred = model.predict(sc.what_is_seen, sc.memory_needed, sc.urgency)
        if pred.action == sc.correct_action:
            correct += 1
    return correct / len(scenarios), correct


def run_benchmark(output_dir: Path) -> Dict[str, object]:
    """Run the 200-scenario closed-loop benchmark and write all output files."""
    scenarios = generate_scenarios()
    model = ClosedLoopDecisionModel()

    class_counts = {
        "check_memory": sum(1 for s in scenarios if s.correct_action == "check_memory"),
        "reply_now": sum(1 for s in scenarios if s.correct_action == "reply_now"),
    }
    majority_class = max(class_counts, key=lambda k: class_counts[k])
    majority_baseline_accuracy = class_counts[majority_class] / len(scenarios)

    round_metrics: List[Dict[str, object]] = []

    def record_round(round_idx: int, updates_in_round: int) -> None:
        acc, correct_count = evaluate_accuracy(model, scenarios)
        probe = model.predict(*PROBE_INPUTS)
        round_metrics.append(
            {
                "round": round_idx,
                "accuracy": round(acc, 6),
                "correct_count": correct_count,
                "total_scenarios": len(scenarios),
                "updates_in_round": updates_in_round,
                "cumulative_updates": model.total_updates,
                "probe_inputs": list(PROBE_INPUTS),
                "probe_action": probe.action,
                "reply_now_probability": round(probe.reply_now_probability, 6),
                "check_memory_probability": round(probe.check_memory_probability, 6),
                "weights": {k: round(v, 6) for k, v in model.weights.items()},
                "bias": round(model.bias, 6),
            }
        )

    # Round 0: before any learning
    record_round(round_idx=0, updates_in_round=0)

    # Rounds 1..TOTAL_ROUNDS: closed-loop decide -> learn(correct_action)
    for round_idx in range(1, TOTAL_ROUNDS + 1):
        updates_before = model.total_updates
        for sc in scenarios:
            model.decide(sc.what_is_seen, sc.memory_needed, sc.urgency)
            model.learn(sc.correct_action)
        updates_in_round = model.total_updates - updates_before
        record_round(round_idx=round_idx, updates_in_round=updates_in_round)

    by_round = {int(entry["round"]): entry for entry in round_metrics}
    results: Dict[str, object] = {
        "dataset": {
            "name": "synthetic_closed_loop_200",
            "scenario_count": len(scenarios),
            "seed": RANDOM_SEED,
            "features": ["what_is_seen", "memory_needed", "urgency"],
            "input_range": [0.0, 1.0],
            "oracle_formula": "2.4 * memory_needed - 1.2 * what_is_seen - 0.9 * urgency + 0.25 >= 0.0 -> check_memory else reply_now",
            "class_distribution": class_counts,
        },
        "metric": "accuracy (correct_predictions / 200)",
        "baselines": {
            "majority_class": majority_class,
            "majority_class_accuracy": round(majority_baseline_accuracy, 6),
            "pre_learning_round_0_accuracy": by_round[0]["accuracy"],
        },
        "summary": {
            "accuracy_before_learning": by_round[0]["accuracy"],
            "accuracy_after_1_round": by_round[1]["accuracy"],
            "accuracy_after_5_rounds": by_round[5]["accuracy"],
            "total_weight_updates": model.total_updates,
        },
        "probe_scenario": {
            "inputs": {"what_is_seen": 0.5, "memory_needed": 0.5, "urgency": 0.5},
            "note": "reply_now_probability and check_memory_probability in learning_curve.csv track this canonical ambiguous probe after each round.",
        },
        "rounds": round_metrics,
    }

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. JSON results
    json_path = output_dir / "benchmark_results.json"
    json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # 2. CSV diagram data
    csv_path = output_dir / "learning_curve.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "round",
                "accuracy",
                "reply_now_probability",
                "check_memory_probability",
            ],
        )
        writer.writeheader()
        for entry in round_metrics:
            writer.writerow(
                {
                    "round": entry["round"],
                    "accuracy": f"{entry['accuracy']:.6f}",
                    "reply_now_probability": f"{entry['reply_now_probability']:.6f}",
                    "check_memory_probability": f"{entry['check_memory_probability']:.6f}",
                }
            )

    # 3. Markdown report
    md_path = output_dir / "benchmark_results.md"
    md_lines = [
        "# Benchmark Results",
        "",
        "## Dataset Description",
        "",
        f"- **Dataset**: `{results['dataset']['name']}` ({SCENARIO_COUNT} deterministic synthetic scenarios, `seed={RANDOM_SEED}`)",
        "- **Inputs**: `what_is_seen`, `memory_needed`, `urgency`, each sampled uniformly in `[0.0, 1.0]`",
        "- **Ground-truth oracle**: `2.4 * memory_needed - 1.2 * what_is_seen - 0.9 * urgency + 0.25 >= 0.0` -> `check_memory`, else `reply_now`",
        f"- **Class balance**: `check_memory` = {class_counts['check_memory']}, `reply_now` = {class_counts['reply_now']}",
        "",
        "## Metric & Baselines",
        "",
        "- **Primary metric**: Classification `accuracy` over all 200 scenarios (`correct_predictions / 200`), evaluated non-mutatingly after each round.",
        f"- **Majority-class baseline**: Always predicting `{majority_class}` yields `{majority_baseline_accuracy:.4f}` ({majority_baseline_accuracy * 100:.2f}%).",
        f"- **Pre-learning model baseline (Round 0)**: `{by_round[0]['accuracy']:.4f}` ({by_round[0]['correct_count']}/200).",
        "",
        "## Headline Accuracy Progression",
        "",
        f"- **Before learning (Round 0)**: `{by_round[0]['accuracy']:.4f}` ({by_round[0]['correct_count']}/200)",
        f"- **After 1 correction round (Round 1)**: `{by_round[1]['accuracy']:.4f}` ({by_round[1]['correct_count']}/200)",
        f"- **After 5 correction rounds (Round 5)**: `{by_round[5]['accuracy']:.4f}` ({by_round[5]['correct_count']}/200)",
        "",
        "## Round-by-Round Learning Curve",
        "",
        "Probabilities below are evaluated on the canonical ambiguous probe `(0.5, 0.5, 0.5)` after each round.",
        "",
        "| Round | Accuracy | Correct / 200 | Updates in Round | Probe Action (0.5/0.5/0.5) | `reply_now_probability` | `check_memory_probability` |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for entry in round_metrics:
        md_lines.append(
            f"| {entry['round']} | {entry['accuracy']:.4f} | {entry['correct_count']}/200 | "
            f"{entry['updates_in_round']} | `{entry['probe_action']}` | "
            f"{entry['reply_now_probability']:.4f} | {entry['check_memory_probability']:.4f} |"
        )
    md_lines.append("")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return results


if __name__ == "__main__":
    summary = run_benchmark(Path(__file__).resolve().parent)
    s = summary["summary"]
    print(f"Before learning (Round 0): {s['accuracy_before_learning']:.4f}")
    print(f"After 1 round  (Round 1): {s['accuracy_after_1_round']:.4f}")
    print(f"After 5 rounds (Round 5): {s['accuracy_after_5_rounds']:.4f}")
    print(f"Total mismatch updates  : {s['total_weight_updates']}")
