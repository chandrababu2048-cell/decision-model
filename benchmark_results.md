# Benchmark Results

## Dataset Description

- **Dataset**: `synthetic_closed_loop_200` (200 deterministic synthetic scenarios, `seed=42`)
- **Inputs**: `what_is_seen`, `memory_needed`, `urgency`, each sampled uniformly in `[0.0, 1.0]`
- **Ground-truth oracle**: `2.4 * memory_needed - 1.2 * what_is_seen - 0.9 * urgency + 0.25 >= 0.0` -> `check_memory`, else `reply_now`
- **Class balance**: `check_memory` = 120, `reply_now` = 80

## Metric & Baselines

- **Primary metric**: Classification `accuracy` over all 200 scenarios (`correct_predictions / 200`), evaluated non-mutatingly after each round.
- **Majority-class baseline**: Always predicting `check_memory` yields `0.6000` (60.00%).
- **Pre-learning model baseline (Round 0)**: `0.7250` (145/200).

## Headline Accuracy Progression

- **Before learning (Round 0)**: `0.7250` (145/200)
- **After 1 correction round (Round 1)**: `0.8900` (178/200)
- **After 5 correction rounds (Round 5)**: `0.9600` (192/200)

## Round-by-Round Learning Curve

Probabilities below are evaluated on the canonical ambiguous probe `(0.5, 0.5, 0.5)` after each round.

| Round | Accuracy | Correct / 200 | Updates in Round | Probe Action (0.5/0.5/0.5) | `reply_now_probability` | `check_memory_probability` |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| 0 | 0.7250 | 145/200 | 0 | `reply_now` | 0.5399 | 0.4601 |
| 1 | 0.8900 | 178/200 | 33 | `check_memory` | 0.4824 | 0.5176 |
| 2 | 0.9050 | 181/200 | 18 | `check_memory` | 0.4716 | 0.5284 |
| 3 | 0.9750 | 195/200 | 16 | `check_memory` | 0.4250 | 0.5750 |
| 4 | 0.9650 | 193/200 | 24 | `check_memory` | 0.4149 | 0.5851 |
| 5 | 0.9600 | 192/200 | 14 | `check_memory` | 0.4152 | 0.5848 |
