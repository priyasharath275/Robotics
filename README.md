# FailureBench v2

**Benchmark for Silent Failures in Embodied LLM Agents**
*Revised to address midterm presentation reviewer comments.*

---

## Reviewer Comments Addressed

### 1. Side-by-side comparison table
Running the benchmark with `--agent all` now automatically prints a formatted
comparison table and a cost/reliability analysis to the console at the end.
The same data is also written to `outputs/summaries/combined_results.csv`.

### 2. Mock vs. Real ALFWorld — clarification
All results in the **midterm presentation (Slides 7–8) were generated using
MockTextEnv**, the built-in deterministic simulation. This is clearly labelled
in every step trace (`"env_mode": "mock"`) and documented in the `--mock_env`
flag help text. See the *Environments* section below.

### 3. Failure injection methodology — operationalization detail
Three failure types are injected independently (5% probability each per step):

| Failure Type | How it's operationalized |
|---|---|
| **Perception corruption** | A keyword swap is applied to the raw observation string (e.g. `apple→mug`, `fridge→cabinet`). Pairs chosen from semantically confusable object/location labels. |
| **Stale feedback** | The injector caches the previous clean observation. On stale-feedback trigger, this cached string is returned instead of the current state — mimicking a stuck sensor or a cached tool response. |
| **Actuation error** | After the agent outputs its intended action, it is silently replaced with a random different admissible action before reaching the environment. The agent receives no notification. |

Constraints: failures only fire after 3 warmup steps; at most 2 failures per episode;
at most 1 failure type per step (by default).

### 4. Cost vs. reliability — is it worth it?
The benchmark now prints a `COST vs. RELIABILITY ANALYSIS` section. Key numbers from
the current 10-episode real-env runs:

| Agent | Avg Tokens/ep | Avg Interactions/ep | Detection Rate | Task Success |
|---|---|---|---|---|
| ReAct | 70,189 | 50.0 | 65% | 0% |
| Reflect | 44,936 | 41.5 | 65% | 20% |
| FailureAware | 54,222 | 49.5 | **75%** | 0% |

**Interpretation:** Reflect offers the best cost/success trade-off (20% task
success at lower cost than ReAct). FailureAware achieves the highest detection
rate (+10pp over the others) but does not yet convert those detections into
completed tasks — the bottleneck is the recovery *strategy* after detection,
not the detection mechanism itself. This is a key direction for the final report.

---

## Quick Start

```bash
# Install dependencies
pip install openai pandas

# For real ALFWorld (optional)
pip install alfworld && alfworld-download
export ALFWORLD_GAME_ROOT=/path/to/json_2.1.1

# Set your HuggingFace token
export HF_TOKEN=hf_your_token_here

# Run all three agents (Mock environment, fast)
python failurebench_runner.py --agent all --mock_env 1 --output_root outputs

# Run on real ALFWorld
python failurebench_runner.py --agent all --mock_env 0 --output_root outputs_real
```

---

## Environments

### Mock ALFWorld (`--mock_env 1`, default)
- Built-in Python class (`MockTextEnv`), no external dependencies.
- Single task: "Put the apple in the fridge."
- Deterministic state machine, fast execution.
- **All midterm results were generated here.**
- Use for: pipeline development, debugging, quick iteration.

### Real ALFWorld (`--mock_env 0`)
- Connects to `textworld.gym` with actual `.tw-pddl` game files.
- Covers multiple task types (clean, heat, cool, examine, pick & place).
- Requires: `pip install alfworld && alfworld-download`.
- Set `ALFWORLD_GAME_ROOT` environment variable.
- Use for: final evaluation, ecological validity.

---

## Agents

| Agent | Strategy | Recovery |
|---|---|---|
| **ReAct** | Thought → Action interleaving | None |
| **Reflect** | Reflects on recent execution before each action | Retries up to 2 steps after silent failure |
| **FailureAware** | Explicit state consistency check before each action | Diagnostic probe actions (look/inventory/examine) up to 3 steps |

---

## Metrics

| Metric | Definition |
|---|---|
| Task success rate | Fraction of episodes where `task_success=True` |
| Silent failure rate | `silent_failures / failures_injected` per episode |
| Detection rate | `failures_detected / failures_injected` per episode |
| Recovery effectiveness | `recoveries_successful / recoveries_attempted` per episode |
| Avg token usage | Total LLM tokens consumed per episode |
| Avg interaction cost | Total environment steps per episode |

**Silent failure** = `failure_injected AND NOT failure_detected`.
Detection is inferred from agent thought (diagnostic language) or action (look/inventory/examine).

---

## File Structure

```
failurebench_v2/
├── failurebench_runner.py      # Main benchmark (this is the rewritten file)
├── envs/
│   └── alfworld_env.py         # Real ALFWorld adapter
├── agents/
│   ├── react_llm_agent.py      # Original ReAct agent (reference)
│   └── random_agent.py         # Random baseline
├── benchmark/
│   ├── failure_injection.py    # Standalone failure injection utilities
│   ├── metrics.py              # Episode + run aggregation
│   ├── state_tracker.py        # State history tracking
│   ├── mismatch_detector.py    # Expected vs observed state comparison
│   └── recovery_policy.py      # Recovery strategy helpers
├── plot_failurebench_results.py # Plotting scripts
├── results_compare.py          # Multi-run comparison utilities
└── outputs/
    ├── summaries/              # JSON + CSV per agent + combined
    ├── traces/                 # Step-level JSONL traces
    └── figures/                # Generated plots
```

---

## Next Steps (from midterm feedback)

1. **Real ALFWorld evaluation** — run `--mock_env 0` with the full game suite.
2. **Improve recovery strategy** — FailureAware detects 75% of failures but
   completes 0% of tasks; the recovery step needs a goal-directed replanning
   component, not just diagnostic probes.
3. **Cost optimization** — explore reducing token use via shorter prompts or
   selective state-checking (only when inconsistency score exceeds a threshold).
4. **Statistical rigour** — increase to 30+ episodes per agent; report
   confidence intervals on all metrics.

---

## Final Extension Added: Robotic Agent Simulation Dashboard

This enhanced folder adds a Streamlit app and analysis scripts that address the final project requirements while keeping the original FailureBench logic intact.

### What is now covered

| Requirement | Status | Where implemented |
|---|---|---|
| Integrating with real ALFWorld | Done | `failurebench_runner.py --mock_env 0` loads real `.tw-pddl` games through `envs/alfworld_env.py` |
| Deploy FailureBench to robotic agents | Simulated deployment done | `dashboard_app.py` and `robotics_analysis.py` map ALFWorld actions to robotics primitives: navigation, manipulation, and perception/checking |
| Manipulation & navigation tasks | Done as simulated robotics task analysis | `robotics_analysis.py` classifies `go to ...` as navigation and `take/put/open/close/clean/heat/cool` as manipulation |
| Improving failure detection calibration | Added | `robotics_analysis.py` computes precision, recall, F1, TP, FP, FN, TN |
| Optimizing cost-reliability trade-off | Added as analysis | `robotics_analysis.py` and dashboard compute detection per 1k tokens, recovery per 1k tokens, and silent failures avoided vs ReAct |
| Visual ALFWorld-style scene | Added | `generate_scene_diagram.py` creates a slide-friendly simulated scene diagram from traces |

### Run from command line

```bash
pip install -r requirements_dashboard.txt
export HF_TOKEN=hf_your_token_here

# Fast simulated robotics-style run using mock environment
python failurebench_runner.py --agent all --mock_env 1 --episodes 5 --max_steps 15 --output_root outputs_dashboard_mock
python robotics_analysis.py --output_root outputs_dashboard_mock
python generate_scene_diagram.py --output_root outputs_dashboard_mock

# Real ALFWorld run, if ALFWorld is installed and downloaded
pip install alfworld
alfworld-download
python failurebench_runner.py --agent all --mock_env 0 --episodes 10 --max_steps 50 --output_root outputs_real_final
python robotics_analysis.py --output_root outputs_real_final
python generate_scene_diagram.py --output_root outputs_real_final
```

### Run dashboard

```bash
pip install -r requirements_dashboard.txt
streamlit run dashboard_app.py
```

The dashboard supports:
- selecting MockTextEnv or Real ALFWorld
- selecting ReAct, Reflect + Retry, Failure-Aware, or all agents
- changing perception corruption, actuation error, and stale feedback rates
- changing episodes and max steps
- viewing live traces
- viewing results tables
- viewing detection calibration
- viewing cost-reliability trade-offs

### Robotics wording for slides/report

Use this wording:

> We deploy FailureBench on simulated robotic agents in ALFWorld. The environment is text-based, but the agent executes robotics-style primitives: navigation actions such as `go to desk` or `go to shelf`, manipulation actions such as `take`, `put`, `open`, and `close`, and perception/checking actions such as `look`, `examine`, and `inventory`. This lets us evaluate failure recovery in simulated robotics tasks without physical hardware.

Avoid saying:

> We deployed on a physical robot.

Instead say:

> We deployed on simulated robotic agents in ALFWorld / TextWorld tasks.
