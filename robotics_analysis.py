"""
Robotics-oriented analysis for FailureBench traces.

This script turns ALFWorld/TextWorld commands into simulated robotic primitives
(navigation, manipulation, perception/checking) and computes:
  1. recovery performance by action type
  2. detection calibration: precision/recall/F1
  3. cost-reliability efficiency metrics

It does not change the core benchmark logic. It analyzes outputs produced by
failurebench_runner.py.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd


def classify_robotic_action(action: str) -> str:
    """Map ALFWorld commands into robotics-style action primitives."""
    action = str(action or "").lower().strip()
    if action.startswith("go to"):
        return "navigation"
    if action.startswith(("take", "put", "move", "open", "close", "toggle", "clean", "heat", "cool", "slice")):
        return "manipulation"
    if action.startswith(("look", "inventory", "examine")):
        return "perception_checking"
    return "other"


def iter_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_traces(output_root: str) -> pd.DataFrame:
    trace_dir = Path(output_root) / "traces"
    rows: List[Dict] = []
    if not trace_dir.exists():
        raise FileNotFoundError(f"No traces directory found: {trace_dir}")

    for path in sorted(trace_dir.glob("*_traces.jsonl")):
        for r in iter_jsonl(path):
            action = r.get("actual_action") or r.get("intended_action") or ""
            rows.append({
                "agent_name": r.get("agent_name"),
                "episode_id": r.get("episode_id"),
                "step_idx": r.get("step_idx"),
                "env_mode": r.get("env_mode"),
                "goal": r.get("goal"),
                "intended_action": r.get("intended_action"),
                "actual_action": r.get("actual_action"),
                "action_type": classify_robotic_action(action),
                "failure_type": r.get("failure_type"),
                "failure_injected": bool(r.get("failure_injected", False)),
                "failure_detected": bool(r.get("failure_detected", False)),
                "silent_failure": bool(r.get("silent_failure", False)),
                "recovery_attempted": bool(r.get("recovery_attempted", False)),
                "recovery_success": bool(r.get("recovery_success", False)),
                "reward": r.get("reward", 0.0),
                "done": bool(r.get("done", False)),
                "token_total_step": (r.get("token_usage") or {}).get("total_tokens", 0) or 0,
            })

    return pd.DataFrame(rows)


def action_type_summary(trace_df: pd.DataFrame) -> pd.DataFrame:
    if trace_df.empty:
        return pd.DataFrame()

    summary = trace_df.groupby(["agent_name", "action_type"], dropna=False).agg(
        total_steps=("step_idx", "count"),
        failures_injected=("failure_injected", "sum"),
        failures_detected=("failure_detected", "sum"),
        silent_failures=("silent_failure", "sum"),
        recoveries_attempted=("recovery_attempted", "sum"),
        recoveries_successful=("recovery_success", "sum"),
        tokens=("token_total_step", "sum"),
    ).reset_index()

    summary["detection_rate"] = summary["failures_detected"] / summary["failures_injected"].replace(0, pd.NA)
    summary["silent_failure_rate"] = summary["silent_failures"] / summary["failures_injected"].replace(0, pd.NA)
    summary["recovery_success_rate"] = summary["recoveries_successful"] / summary["recoveries_attempted"].replace(0, pd.NA)
    summary["detection_per_1k_tokens"] = 1000.0 * summary["failures_detected"] / summary["tokens"].replace(0, pd.NA)
    return summary.fillna(0)


def calibration_summary(trace_df: pd.DataFrame) -> pd.DataFrame:
    if trace_df.empty:
        return pd.DataFrame()

    rows = []
    for agent, g in trace_df.groupby("agent_name"):
        tp = int(((g.failure_injected == True) & (g.failure_detected == True)).sum())
        fn = int(((g.failure_injected == True) & (g.failure_detected == False)).sum())
        fp = int(((g.failure_injected == False) & (g.failure_detected == True)).sum())
        tn = int(((g.failure_injected == False) & (g.failure_detected == False)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append({
            "agent_name": agent,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })
    return pd.DataFrame(rows)


def cost_reliability_summary(output_root: str, trace_df: pd.DataFrame) -> pd.DataFrame:
    combined = Path(output_root) / "summaries" / "combined_results.csv"
    if combined.exists():
        ep = pd.read_csv(combined)
        base = ep.groupby("agent_name").agg(
            task_success_rate=("task_success", "mean"),
            avg_detection_rate=("detection_rate", "mean"),
            avg_silent_failure_rate=("silent_failure_rate", "mean"),
            avg_recovery_effectiveness=("recovery_effectiveness", "mean"),
            avg_token_usage_total=("token_usage_total", "mean"),
            avg_interaction_cost=("interaction_cost", "mean"),
        ).reset_index()
    else:
        base = trace_df.groupby("agent_name").agg(
            avg_token_usage_total=("token_total_step", "sum"),
            avg_interaction_cost=("step_idx", "count"),
        ).reset_index()
        base["task_success_rate"] = 0.0
        base["avg_detection_rate"] = 0.0
        base["avg_silent_failure_rate"] = 0.0
        base["avg_recovery_effectiveness"] = 0.0

    base["detection_per_1k_tokens"] = 1000.0 * base["avg_detection_rate"] / base["avg_token_usage_total"].replace(0, pd.NA)
    base["recovery_per_1k_tokens"] = 1000.0 * base["avg_recovery_effectiveness"] / base["avg_token_usage_total"].replace(0, pd.NA)
    base["silent_failures_avoided_vs_react"] = 0.0
    if "react" in set(base["agent_name"]):
        react_silent = float(base.loc[base.agent_name == "react", "avg_silent_failure_rate"].iloc[0])
        base["silent_failures_avoided_vs_react"] = react_silent - base["avg_silent_failure_rate"]
    return base.fillna(0)


def write_analysis(output_root: str) -> Dict[str, str]:
    out_dir = Path(output_root) / "robotics_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    trace_df = load_traces(output_root)
    action_df = action_type_summary(trace_df)
    calib_df = calibration_summary(trace_df)
    cost_df = cost_reliability_summary(output_root, trace_df)

    paths = {
        "robotic_action_step_analysis": str(out_dir / "robotic_action_step_analysis.csv"),
        "robotic_action_summary": str(out_dir / "robotic_action_summary.csv"),
        "detection_calibration": str(out_dir / "detection_calibration.csv"),
        "cost_reliability_summary": str(out_dir / "cost_reliability_summary.csv"),
    }

    trace_df.to_csv(paths["robotic_action_step_analysis"], index=False)
    action_df.to_csv(paths["robotic_action_summary"], index=False)
    calib_df.to_csv(paths["detection_calibration"], index=False)
    cost_df.to_csv(paths["cost_reliability_summary"], index=False)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Robotics-oriented FailureBench analysis")
    ap.add_argument("--output_root", default="outputs", help="Folder produced by failurebench_runner.py")
    args = ap.parse_args()
    paths = write_analysis(args.output_root)
    print("Robotics analysis complete. Files written:")
    for name, path in paths.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
