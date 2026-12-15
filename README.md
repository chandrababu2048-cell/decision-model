# Closed-Loop Decision Model MVP

A pure-Python, zero-dependency closed-loop binary decision model that chooses between `reply_now` and `check_memory`, learns online from corrective feedback (`learn(correct_action)`), and produces reproducible benchmark and visualization artifacts.

## How It Works

Given three normalized inputs in `[0.0, 1.0]` (`what_is_seen`, `memory_needed`, `urgency`), `ClosedLoopDecisionModel` computes:

```text
logit = w_seen * what_is_seen + w_memory * memory_needed + w_urgency * urgency + bias
p_check_memory = sigmoid(logit)
p_reply_now = 1.0 - p_check_memory
```

- If `p_check_memory >= 0.5`, `decide(...)` returns `"check_memory"`; otherwise `"reply_now"`.
- Calling `learn(correct_action)` compares `correct_action` against the most recent decision. Only on a mismatch (`predicted_action != correct_action`), it updates each weight and the bias via logistic gradient descent (`lr = 0.5`):
  - `error = target - p_check_memory` (where `target = 1.0` for `check_memory`, `0.0` for `reply_now`)
  - `w_i += lr * error * x_i`
  - `bias += lr * error`

### Ambiguous `0.5 / 0.5 / 0.5` Single-Correction Example

With default initial parameters (`what_is_seen = -0.6`, `memory_needed = 1.2`, `urgency = -0.6`, `bias = -0.16`, `learning_rate = 0.5`):

- Before learning: `decide(0.5, 0.5, 0.5)` outputs `reply_now` with `probability = 0.460085` (`check_memory_probability = 0.460085`, `reply_now_probability = 0.539915`).
- After one `learn("check_memory")` call: `decide(0.5, 0.5, 0.5)` flips to `check_memory` with `probability = 0.577477` (`check_memory_probability = 0.577477`, `reply_now_probability = 0.422523`).

## Repository Files

- `decision_model.py` — Pure-Python `ClosedLoopDecisionModel` implementation.
- `test_decision_model.py` — 9 `unittest` unit tests verifying inference, single-correction shift, no-op on match, determinism, validation, and error handling.
- `benchmark.py` — Runs 200 deterministic synthetic scenarios (`seed=42`) for 5 correction rounds and exports `benchmark_results.json`, `benchmark_results.md`, and `learning_curve.csv`.
- `plot_learning_curve.py` — Pure-Python PNG encoder (`struct` + `zlib`) that reads **only** `learning_curve.csv` and renders `learning_curve.png`.
- `benchmark_results.json` / `benchmark_results.md` — Benchmark dataset spec, baselines, and round-by-round metrics.
- `learning_curve.csv` / `learning_curve.png` — Exported learning curve data and rendered chart.

## How to Run

Requires Python 3 (standard library only, no external packages):

```bash
# 1. Run unit tests
python3 -m unittest -v test_decision_model.py

# 2. Run 200-scenario closed-loop benchmark (writes JSON, MD, CSV)
python3 benchmark.py

# 3. Generate learning_curve.png from learning_curve.csv only
python3 plot_learning_curve.py
```

## Verified Results Summary

From `benchmark_results.json`, `benchmark_results.md`, and `learning_curve.csv`:

| Metric / Stage | Value | Source |
| --- | --- | --- |
| Majority-class baseline (`check_memory`) | `0.6000` (120/200) | `benchmark_results.json` / `benchmark_results.md` |
| Accuracy before learning (Round 0) | `0.7250` (145/200) | `benchmark_results.json` / `learning_curve.csv` |
| Accuracy after 1 correction round (Round 1) | `0.8900` (178/200) | `benchmark_results.json` / `learning_curve.csv` |
| Accuracy after 5 correction rounds (Round 5) | `0.9600` (192/200) | `benchmark_results.json` / `learning_curve.csv` |

![Closed-Loop Decision Model Learning Curve](learning_curve.png)
