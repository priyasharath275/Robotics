# FailureAware v2 Changes

This folder keeps the original FailureBench v2 logic, dashboard, real ALFWorld adapter, and robotics analysis scripts, but applies two fixes needed after the latest real ALFWorld run.

## 1. Improved Failure-Aware recovery

The previous FailureAware agent detected failures well, but recovery was mostly diagnostic (`look`, `inventory`, `examine`). This could detect state mismatch but often did not move the agent back toward task completion.

The recovery block in `failurebench_runner.py` now does:

1. One diagnostic state refresh when available.
2. Goal-directed recovery actions based on overlap with the task goal.
3. Robotics-style primitive preference: `go to`, `take`, `put`, `open`, `close`, `move`, `heat`, `cool`, `clean`, `toggle`, `examine`.
4. Avoids immediately repeating the failed action.

This is intended to improve FailureAware task success while preserving its reliability advantage.

## 2. Dynamic cost-vs-reliability interpretation

The old cost-analysis text had hardcoded numbers from an older run. It now computes the interpretation dynamically from the actual current run.

## Recommended rerun

Only rerun FailureAware first:

```bash
HF_TOKEN=$HF_TOKEN python failurebench_runner.py \
  --agent aware \
  --mock_env 0 \
  --episodes 10 \
  --max_steps 50 \
  --perception_prob 0.05 \
  --actuation_prob 0.05 \
  --stale_prob 0.05 \
  --output_root outputs_real_alfworld_aware_v2
```

Then compare old vs new FailureAware:

```python
import pandas as pd

old = pd.read_csv("outputs_real_alfworld/summaries/aware_episodes.csv")
new = pd.read_csv("outputs_real_alfworld_aware_v2/summaries/aware_episodes.csv")

cols = [
    "task_success",
    "detection_rate",
    "silent_failure_rate",
    "recovery_effectiveness",
    "token_usage_total",
    "interaction_cost",
]

print("OLD Aware:")
print(old[cols].mean())

print("\nNEW Aware:")
print(new[cols].mean())
```
