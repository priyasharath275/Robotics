from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _find_latest_results_csv() -> Path:
    candidates = [
        Path("outputs_real_test/summaries/combined_results.csv"),
        Path("outputs/summaries/combined_results.csv"),
    ]
    existing = [p for p in candidates if p.exists()]
    if not existing:
        raise FileNotFoundError(
            "Could not find combined_results.csv in either "
            "'outputs_real_test/summaries' or 'outputs/summaries'."
        )
    return max(existing, key=lambda p: p.stat().st_mtime)


def _figure_dir_for(csv_path: Path) -> Path:
    if "outputs_real_test" in str(csv_path):
        return Path("outputs_real_test/figures")
    return Path("outputs/figures")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _coerce_bool_series(series: pd.Series) -> pd.Series:
    lowered = series.astype(str).str.strip().str.lower()
    mapped = lowered.map(
        {
            "true": 1,
            "false": 0,
            "1": 1,
            "0": 0,
            "yes": 1,
            "no": 0,
        }
    )
    return mapped.fillna(0).astype(float)


def _ensure_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def save_bar(df: pd.DataFrame, metric: str, ylabel: str, filename: str, fig_dir: Path) -> None:
    if metric not in df.columns:
        print(f"Skipping bar plot for missing column: {metric}")
        return

    grouped = df.groupby("agent_name", as_index=False)[metric].mean(numeric_only=True)
    grouped = grouped.dropna(subset=[metric])

    if grouped.empty:
        print(f"Skipping empty bar plot for: {metric}")
        return

    plt.figure(figsize=(7, 5))
    plt.bar(grouped["agent_name"], grouped[metric])
    plt.xlabel("Agent")
    plt.ylabel(ylabel)
    plt.title(f"{ylabel} by Agent")
    plt.tight_layout()
    plt.savefig(fig_dir / filename, dpi=200)
    plt.close()


def save_scatter(
    df: pd.DataFrame,
    x: str,
    y: str,
    xlabel: str,
    ylabel: str,
    filename: str,
    fig_dir: Path,
) -> None:
    if x not in df.columns or y not in df.columns:
        print(f"Skipping scatter plot because columns are missing: x={x}, y={y}")
        return

    grouped = df.groupby("agent_name", as_index=False).mean(numeric_only=True)
    grouped = grouped.dropna(subset=[x, y])

    if grouped.empty:
        print(f"Skipping empty scatter plot for: {x} vs {y}")
        return

    plt.figure(figsize=(7, 5))
    for _, row in grouped.iterrows():
        plt.scatter(row[x], row[y], s=120)
        plt.text(row[x], row[y], str(row["agent_name"]))

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(f"{ylabel} vs {xlabel}")
    plt.tight_layout()
    plt.savefig(fig_dir / filename, dpi=200)
    plt.close()


def main() -> None:
    csv_path = _find_latest_results_csv()
    fig_dir = _figure_dir_for(csv_path)
    ensure_dir(fig_dir)

    print(f"Using results file: {csv_path}")

    df = pd.read_csv(csv_path)

    if "agent_name" not in df.columns:
        raise ValueError("Expected column 'agent_name' not found in results CSV.")

    if "task_success" in df.columns:
        df["task_success"] = _coerce_bool_series(df["task_success"])

    numeric_candidates = [
        "task_success",
        "episode_reward",
        "detection_rate",
        "silent_failure_rate",
        "recovery_effectiveness",
        "token_usage_total",
        "interaction_cost",
        "elapsed_sec",
        "num_steps",
        "failure_injected_count",
        "failure_detected_count",
        "recoveries_attempted",
        "recoveries_successful",
    ]
    df = _ensure_numeric(df, numeric_candidates)

    save_bar(df, "task_success", "Task Success Rate", "success_rate.png", fig_dir)
    save_bar(df, "episode_reward", "Average Episode Reward", "episode_reward.png", fig_dir)
    save_bar(df, "detection_rate", "Failure Detection Rate", "detection_rate.png", fig_dir)
    save_bar(df, "silent_failure_rate", "Silent Failure Rate", "silent_failure_rate.png", fig_dir)
    save_bar(df, "recovery_effectiveness", "Recovery Effectiveness", "recovery_effectiveness.png", fig_dir)
    save_bar(df, "token_usage_total", "Average Token Usage", "token_cost.png", fig_dir)
    save_bar(df, "interaction_cost", "Average Environment Interactions", "interaction_cost.png", fig_dir)

    save_scatter(
        df=df,
        x="token_usage_total",
        y="task_success",
        xlabel="Average Token Usage",
        ylabel="Task Success Rate",
        filename="efficiency_tradeoff_tokens_vs_success.png",
        fig_dir=fig_dir,
    )

    save_scatter(
        df=df,
        x="interaction_cost",
        y="task_success",
        xlabel="Average Environment Interactions",
        ylabel="Task Success Rate",
        filename="efficiency_tradeoff_interactions_vs_success.png",
        fig_dir=fig_dir,
    )

    if {"silent_failure_rate", "recovery_effectiveness"}.issubset(df.columns):
        save_scatter(
            df=df,
            x="silent_failure_rate",
            y="recovery_effectiveness",
            xlabel="Silent Failure Rate",
            ylabel="Recovery Effectiveness",
            filename="reliability_tradeoff.png",
            fig_dir=fig_dir,
        )

    print(f"Saved plots to {fig_dir}")


if __name__ == "__main__":
    main()