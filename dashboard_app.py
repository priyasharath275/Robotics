"""
Streamlit dashboard for FailureBench — Robotic Agent Simulation.

This app wraps the existing failurebench_runner.py logic. It can run MockTextEnv
or Real ALFWorld, expose failure-injection controls, and visualize:
  - real/mock simulation traces
  - simulated robotic primitives: navigation, manipulation, checking
  - detection calibration: precision / recall / F1
  - cost vs reliability efficiency
"""
from __future__ import annotations

import importlib
import io
import os
import traceback
from contextlib import redirect_stdout

import pandas as pd
import streamlit as st

import failurebench_runner as fb
from robotics_analysis import (
    action_type_summary,
    calibration_summary,
    classify_robotic_action,
    cost_reliability_summary,
    write_analysis,
)

st.set_page_config(page_title="FailureBench — Robotic Agent Simulation", layout="wide")
st.title("FailureBench — Robotic Agent Simulation")
st.caption(
    "Simulated recovery in robotics-style ALFWorld tasks: navigation, manipulation, "
    "failure detection, calibration, and cost-reliability analysis."
)


AGENT_LABELS = {
    "ReAct (baseline)": "react",
    "Reflect + Retry": "reflect",
    "Failure-Aware": "aware",
}


def run_simulation(
    selected_agents,
    environment,
    episodes,
    max_steps,
    perception_prob,
    actuation_prob,
    stale_prob,
    output_root,
    hf_token,
    alfworld_root,
):
    importlib.reload(fb)
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    if alfworld_root:
        os.environ["ALFWORLD_GAME_ROOT"] = alfworld_root

    logs = io.StringIO()
    summaries = {}
    with redirect_stdout(logs):
        fb.set_seed(fb.DEFAULT_SEED)
        fb.ensure_dir(output_root)
        use_mock = environment == "MockTextEnv"
        print("FailureBench dashboard run")
        print(f"Environment: {environment}")
        print(f"Agents: {selected_agents}")
        print(f"Episodes: {episodes}, Max steps: {max_steps}")
        print(
            f"Failure probabilities: perception={perception_prob:.2%}, "
            f"actuation={actuation_prob:.2%}, stale={stale_prob:.2%}"
        )
        for agent in selected_agents:
            summaries[agent] = fb.run_benchmark(
                agent,
                use_mock_env=use_mock,
                output_root=output_root,
                episodes=episodes,
                max_steps=max_steps,
                perception_prob=perception_prob,
                actuation_prob=actuation_prob,
                stale_prob=stale_prob,
            )
        fb.combine_agent_csvs(output_root)
        if len(summaries) > 1:
            fb.print_comparison_table(summaries)
            fb.print_cost_benefit_analysis(summaries)
        try:
            write_analysis(output_root)
            print("Robotics analysis generated.")
        except Exception as exc:
            print(f"[WARN] Robotics analysis failed: {exc}")

    return logs.getvalue()


def load_outputs(output_root: str):
    summary_path = os.path.join(output_root, "summaries", "combined_results.csv")
    episode_df = pd.read_csv(summary_path) if os.path.exists(summary_path) else pd.DataFrame()

    trace_rows = []
    trace_dir = os.path.join(output_root, "traces")
    if os.path.isdir(trace_dir):
        import json
        for name in sorted(os.listdir(trace_dir)):
            if name.endswith("_traces.jsonl"):
                with open(os.path.join(trace_dir, name), "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            row = json.loads(line)
                            row["action_type"] = classify_robotic_action(row.get("actual_action") or row.get("intended_action"))
                            trace_rows.append(row)
    trace_df = pd.DataFrame(trace_rows)
    return episode_df, trace_df


if "logs" not in st.session_state:
    st.session_state.logs = ""
if "output_root" not in st.session_state:
    st.session_state.output_root = "dashboard_outputs"
if "error" not in st.session_state:
    st.session_state.error = ""

setup, live, results, calibration, cost = st.tabs([
    "Setup", "Live Simulation", "Results", "Calibration", "Cost Analysis"
])

with setup:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Task type")
        task_type = st.radio(
            "Choose robotics-style task framing",
            ["Manipulation (pick, place, clean, heat)", "Navigation (room-to-room patrol)", "Mixed (manipulation + navigation)"],
        )
        environment = st.radio("Environment", ["MockTextEnv", "Real ALFWorld"], index=0)
    with col2:
        st.subheader("Agent")
        all_agents = st.checkbox("Run all agents", value=False)
        if all_agents:
            selected_agents = ["react", "reflect", "aware"]
            st.info("Running ReAct, Reflect + Retry, and Failure-Aware.")
        else:
            selected_agents = [AGENT_LABELS[st.radio("Choose agent", list(AGENT_LABELS.keys()))]]

        hf_token = st.text_input("HF_TOKEN", value=os.environ.get("HF_TOKEN", ""), type="password")
        alfworld_root = st.text_input(
            "ALFWORLD_GAME_ROOT (only needed for real ALFWorld)",
            value=os.environ.get("ALFWORLD_GAME_ROOT", ""),
        )

    st.divider()
    c1, c2, c3 = st.columns(3)
    perception = c1.slider("Perception corruption", 0, 50, 5, step=1) / 100.0
    actuation = c2.slider("Actuation error", 0, 50, 5, step=1) / 100.0
    stale = c3.slider("Stale feedback", 0, 50, 5, step=1) / 100.0

    c4, c5 = st.columns(2)
    episodes = c4.slider("Episodes", 1, 30, 5, step=1)
    max_steps = c5.slider("Max steps / episode", 5, 100, 15, step=5)
    output_root = st.text_input("Output folder", value=st.session_state.output_root)

    st.info(
        "Robotics simulation framing: ALFWorld commands are mapped into robot primitives. "
        "Examples: 'go to desk' = navigation; 'take/put/open/close' = manipulation; "
        "'look/examine/inventory' = perception/checking. No hardware is required."
    )

    if st.button("Run simulation ↗", use_container_width=False):
        st.session_state.error = ""
        st.session_state.output_root = output_root
        try:
            st.session_state.logs = run_simulation(
                selected_agents=selected_agents,
                environment=environment,
                episodes=episodes,
                max_steps=max_steps,
                perception_prob=perception,
                actuation_prob=actuation,
                stale_prob=stale,
                output_root=output_root,
                hf_token=hf_token,
                alfworld_root=alfworld_root,
            )
            st.success("Simulation completed.")
        except Exception:
            st.session_state.error = traceback.format_exc()
            st.error("Simulation failed. See error below.")
            st.code(st.session_state.error)

with live:
    st.subheader("Console log")
    st.text_area("Simulation output", st.session_state.logs or "Run a simulation first.", height=280)

    episode_df, trace_df = load_outputs(st.session_state.output_root)
    if not trace_df.empty:
        st.subheader("Step-level trace")
        f1, f2, f3 = st.columns(3)
        agent_filter = f1.selectbox("Agent", ["All"] + sorted(trace_df.agent_name.dropna().unique().tolist()))
        action_filter = f2.selectbox("Action type", ["All"] + sorted(trace_df.action_type.dropna().unique().tolist()))
        failure_filter = f3.selectbox("Failure", ["All", "Injected", "Silent", "Detected"])
        view = trace_df.copy()
        if agent_filter != "All":
            view = view[view.agent_name == agent_filter]
        if action_filter != "All":
            view = view[view.action_type == action_filter]
        if failure_filter == "Injected":
            view = view[view.failure_injected == True]
        elif failure_filter == "Silent":
            view = view[view.silent_failure == True]
        elif failure_filter == "Detected":
            view = view[view.failure_detected == True]
        cols = [
            "episode_id", "step_idx", "agent_name", "action_type", "goal",
            "intended_action", "actual_action", "failure_type", "failure_injected",
            "failure_detected", "silent_failure", "recovery_attempted", "recovery_success",
        ]
        st.dataframe(view[[c for c in cols if c in view.columns]], height=430, use_container_width=True)

with results:
    episode_df, trace_df = load_outputs(st.session_state.output_root)
    if episode_df.empty:
        st.info("No results yet. Run a simulation first.")
    else:
        st.subheader("Episode results")
        st.dataframe(episode_df, use_container_width=True)
        mean_df = episode_df.groupby("agent_name")[[
            "task_success", "detection_rate", "silent_failure_rate", "recovery_effectiveness",
            "token_usage_total", "interaction_cost",
        ]].mean()
        st.subheader("Agent comparison")
        st.dataframe(mean_df, use_container_width=True)
        st.bar_chart(mean_df[["task_success", "detection_rate", "silent_failure_rate", "recovery_effectiveness"]])
        if not trace_df.empty:
            st.subheader("Robotics primitive summary")
            action_df = action_type_summary(trace_df)
            st.dataframe(action_df, use_container_width=True)
            if not action_df.empty:
                st.bar_chart(action_df.pivot(index="action_type", columns="agent_name", values="detection_rate"))

with calibration:
    episode_df, trace_df = load_outputs(st.session_state.output_root)
    if trace_df.empty:
        st.info("No traces yet. Run a simulation first.")
    else:
        st.subheader("Failure detection calibration")
        calib = calibration_summary(trace_df)
        st.dataframe(calib, use_container_width=True)
        if not calib.empty:
            st.bar_chart(calib.set_index("agent_name")[["precision", "recall", "f1"]])
        st.caption("Calibration is computed as TP/FP/FN/TN over step-level injected vs detected failures.")

with cost:
    episode_df, trace_df = load_outputs(st.session_state.output_root)
    if trace_df.empty:
        st.info("No traces yet. Run a simulation first.")
    else:
        st.subheader("Cost-reliability trade-off")
        cost_df = cost_reliability_summary(st.session_state.output_root, trace_df)
        st.dataframe(cost_df, use_container_width=True)
        if not cost_df.empty:
            cols = ["avg_token_usage_total", "avg_detection_rate", "avg_silent_failure_rate", "detection_per_1k_tokens"]
            st.bar_chart(cost_df.set_index("agent_name")[[c for c in cols if c in cost_df.columns]])
        st.markdown(
            """
**How to interpret this tab**
- Lower token usage means lower cost.
- Higher detection rate means stronger reliability.
- `detection_per_1k_tokens` is a simple efficiency score.
- `silent_failures_avoided_vs_react` shows reliability gain relative to the ReAct baseline.
"""
        )
