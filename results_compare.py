from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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


def _safe_grouped_mean(df: pd.DataFrame) -> pd.DataFrame:
    if "agent_name" not in df.columns:
        raise ValueError("Expected column 'agent_name' not found in results CSV.")
    grouped = df.groupby("agent_name", as_index=False).mean(numeric_only=True)
    return grouped.sort_values("agent_name").reset_index(drop=True)


def _add_bar_labels(ax, values, fmt="{:.2f}", y_offset_ratio=0.015):
    ymax = ax.get_ylim()[1] if ax.get_ylim()[1] != 0 else 1.0
    for i, v in enumerate(values):
        if pd.isna(v):
            continue
        ax.text(i, v + ymax * y_offset_ratio, fmt.format(v), ha="center", va="bottom", fontsize=9)


def _has_cols(df: pd.DataFrame, cols: list[str]) -> bool:
    return all(col in df.columns for col in cols)


def save_bar(grouped: pd.DataFrame, agents: list[str], x: np.ndarray, bar_colors: list[str],
             out_dir: Path, metric: str, title: str, ylabel: str, filename: str,
             ylim=None, display_col: str | None = None) -> None:
    col = display_col or metric
    if col not in grouped.columns:
        print(f"Skipping missing metric: {col}")
        return

    values = grouped[col].astype(float).values

    plt.figure(figsize=(8, 5))
    plt.bar(x, values, color=bar_colors, edgecolor="black", linewidth=1.0)
    plt.xticks(x, agents, fontsize=11)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.grid(axis="y", linestyle="--", alpha=0.35)

    if ylim is not None:
        plt.ylim(*ylim)

    _add_bar_labels(plt.gca(), values, fmt="{:.2f}")
    plt.tight_layout()
    plt.savefig(out_dir / filename, dpi=220)
    plt.close()


def save_grouped_bar(grouped: pd.DataFrame, agents: list[str], x: np.ndarray, out_dir: Path,
                     cols: list[str], labels: list[str], title: str, ylabel: str,
                     filename: str, ylim=None, colors=None) -> None:
    if not _has_cols(grouped, cols):
        missing = [c for c in cols if c not in grouped.columns]
        print(f"Skipping grouped plot '{filename}' because columns are missing: {missing}")
        return

    width = 0.35
    plt.figure(figsize=(8.5, 5.5))

    for i, col in enumerate(cols):
        vals = grouped[col].astype(float).values
        shift = (i - (len(cols) - 1) / 2) * width
        color = colors[i] if colors is not None else None
        plt.bar(
            x + shift,
            vals,
            width=width,
            label=labels[i],
            color=color,
            edgecolor="black",
            linewidth=1.0,
        )

    plt.xticks(x, agents, fontsize=11)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.35)

    if ylim is not None:
        plt.ylim(*ylim)

    plt.tight_layout()
    plt.savefig(out_dir / filename, dpi=220)
    plt.close()


def save_scatter(grouped: pd.DataFrame, out_dir: Path, agent_colors: dict[str, str],
                 x_col: str, y_col: str, title: str, xlabel: str, ylabel: str,
                 filename: str, annotate: bool = True) -> None:
    if not _has_cols(grouped, [x_col, y_col]):
        print(f"Skipping scatter '{filename}' because columns are missing: {[x_col, y_col]}")
        return

    plot_df = grouped.dropna(subset=[x_col, y_col])
    if plot_df.empty:
        print(f"Skipping scatter '{filename}' because no valid rows remain.")
        return

    plt.figure(figsize=(7.5, 5.5))
    for _, row in plot_df.iterrows():
        agent = row["agent_name"]
        plt.scatter(
            row[x_col],
            row[y_col],
            s=220,
            color=agent_colors.get(agent, "#9C755F"),
            edgecolor="black",
            linewidth=1.0,
            alpha=0.9,
        )
        if annotate:
            plt.text(row[x_col], row[y_col], f"  {agent}", fontsize=11, va="center")

    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_dir / filename, dpi=220)
    plt.close()


def save_radar(grouped: pd.DataFrame, agents: list[str], out_dir: Path,
               agent_colors: dict[str, str], filename: str = "14_radar_reliability_summary.png") -> None:
    radar_metrics = [
        ("task_success", "Success"),
        ("detection_rate_display", "Detection"),
        ("recovery_effectiveness", "Recovery"),
        ("silent_failure_rate", "Silent Fail\n(Inv)"),
        ("token_usage_total", "Token Cost\n(Inv)"),
        ("interaction_cost", "Interaction\nCost (Inv)"),
    ]

    if not _has_cols(grouped, [m[0] for m in radar_metrics]):
        missing = [m[0] for m in radar_metrics if m[0] not in grouped.columns]
        print(f"Skipping radar plot because columns are missing: {missing}")
        return

    values = []
    labels = []
    for col, label in radar_metrics:
        labels.append(label)
        vals = grouped[col].astype(float).values.copy()

        if np.all(np.isnan(vals)):
            vals = np.zeros_like(vals, dtype=float)

        max_v = np.nanmax(vals) if not np.all(np.isnan(vals)) else 1.0
        if max_v == 0:
            max_v = 1.0

        if col in ["silent_failure_rate", "token_usage_total", "interaction_cost"]:
            vals = 1.0 - (vals / max_v)
        else:
            vals = vals / max_v

        values.append(vals)

    values = np.array(values).T
    num_vars = len(labels)

    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]

    plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, polar=True)

    for i, agent in enumerate(agents):
        vals = values[i].tolist()
        vals += vals[:1]
        color = agent_colors.get(agent, "#9C755F")
        ax.plot(angles, vals, linewidth=2.5, label=agent, color=color)
        ax.fill(angles, vals, alpha=0.18, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels([])
    ax.set_title("FailureBench Reliability Summary (Normalized)", fontsize=14, fontweight="bold", pad=25)
    plt.legend(loc="upper right", bbox_to_anchor=(1.18, 1.12))
    plt.tight_layout()
    plt.savefig(out_dir / filename, dpi=220)
    plt.close()


def save_dashboard(grouped: pd.DataFrame, agents: list[str], x: np.ndarray,
                   bar_colors: list[str], out_dir: Path,
                   filename: str = "15_failurebench_results_dashboard.png") -> None:
    dashboard_specs = [
        ("task_success", "Task Success Rate", "Rate", (0, 1.05)),
        ("episode_reward", "Episode Reward", "Reward", None),
        ("silent_failure_rate", "Silent Failure Rate", "Rate", (0, 1.05)),
        ("detection_rate_display", "Detection Rate", "Rate", (0, 1.05)),
        ("recovery_effectiveness", "Recovery Effectiveness", "Rate", (0, 1.05)),
        ("token_usage_total", "Avg Token Usage", "Tokens", None),
        ("interaction_cost", "Interaction Cost", "Steps", None),
        ("failure_injected_count", "Injected Failures", "Count", None),
        ("failure_detected_count", "Detected Failures", "Count", None),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    axes = axes.flatten()

    for ax, spec in zip(axes, dashboard_specs):
        col, title, ylabel, ylim = spec
        if col not in grouped.columns:
            ax.set_visible(False)
            continue

        vals = grouped[col].astype(float).values
        ax.bar(x, vals, color=bar_colors, edgecolor="black", linewidth=1.0)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(agents, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        if ylim is not None:
            ax.set_ylim(*ylim)

    fig.suptitle("FailureBench Results Dashboard", fontsize=18, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_dir / filename, dpi=220)
    plt.close()


def main() -> None:
    csv_path = _find_latest_results_csv()
    out_dir = _figure_dir_for(csv_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using results file: {csv_path}")

    df = pd.read_csv(csv_path)

    if "task_success" in df.columns:
        df["task_success"] = _coerce_bool_series(df["task_success"])

    numeric_cols = [
        "task_success",
        "episode_reward",
        "failure_injected_count",
        "failure_detected_count",
        "detection_rate",
        "silent_failures",
        "silent_failure_rate",
        "recoveries_attempted",
        "recoveries_successful",
        "recovery_effectiveness",
        "token_usage_total",
        "interaction_cost",
        "elapsed_sec",
        "num_steps",
    ]
    df = _ensure_numeric(df, numeric_cols)

    if "detection_rate" in df.columns:
        df["detection_rate_display"] = df["detection_rate"].clip(lower=0, upper=1.0)
    else:
        df["detection_rate_display"] = 0.0

    grouped = _safe_grouped_mean(df)
    agents = grouped["agent_name"].tolist()
    x = np.arange(len(agents))

    agent_colors = {
        "react": "#4E79A7",
        "reflect": "#F28E2B",
        "aware": "#59A14F",
    }
    bar_colors = [agent_colors.get(a, "#9C755F") for a in agents]

    metric_colors = {
        "success": "#4E79A7",
        "reward": "#76B7B2",
        "silent": "#E15759",
        "detect": "#59A14F",
        "recover": "#AF7AA1",
        "token": "#EDC948",
        "interaction": "#FF9DA7",
        "elapsed": "#9C755F",
        "injected": "#F28E2B",
        "detected": "#2E86AB",
    }

    save_bar(
        grouped, agents, x, bar_colors, out_dir,
        metric="task_success",
        title="Task Success Rate by Agent",
        ylabel="Success Rate",
        filename="01_task_success_rate.png",
        ylim=(0, 1.05),
    )

    save_bar(
        grouped, agents, x, bar_colors, out_dir,
        metric="episode_reward",
        title="Episode Reward by Agent",
        ylabel="Average Reward",
        filename="02_episode_reward.png",
    )

    save_bar(
        grouped, agents, x, bar_colors, out_dir,
        metric="silent_failure_rate",
        title="Silent Failure Rate by Agent",
        ylabel="Silent Failure Rate",
        filename="03_silent_failure_rate.png",
        ylim=(0, 1.05),
    )

    save_bar(
        grouped, agents, x, bar_colors, out_dir,
        metric="detection_rate",
        display_col="detection_rate_display",
        title="Detection Rate by Agent",
        ylabel="Detection Rate",
        filename="04_detection_rate.png",
        ylim=(0, 1.05),
    )

    save_bar(
        grouped, agents, x, bar_colors, out_dir,
        metric="recovery_effectiveness",
        title="Recovery Effectiveness by Agent",
        ylabel="Recovery Effectiveness",
        filename="05_recovery_effectiveness.png",
        ylim=(0, 1.05),
    )

    save_bar(
        grouped, agents, x, bar_colors, out_dir,
        metric="token_usage_total",
        title="Average Token Usage by Agent",
        ylabel="Tokens",
        filename="06_token_usage.png",
    )

    save_bar(
        grouped, agents, x, bar_colors, out_dir,
        metric="interaction_cost",
        title="Average Interaction Cost by Agent",
        ylabel="Environment Steps",
        filename="07_interaction_cost.png",
    )

    save_grouped_bar(
        grouped, agents, x, out_dir,
        cols=["failure_injected_count", "failure_detected_count"],
        labels=["Injected Failures", "Detected Failures"],
        title="Injected vs Detected Failures",
        ylabel="Average Count",
        filename="08_injected_vs_detected.png",
        colors=[metric_colors["injected"], metric_colors["detected"]],
    )

    save_grouped_bar(
        grouped, agents, x, out_dir,
        cols=["task_success", "silent_failure_rate", "detection_rate_display"],
        labels=["Success", "Silent Failure", "Detection"],
        title="Reliability Comparison Across Agents",
        ylabel="Rate",
        filename="09_reliability_comparison.png",
        ylim=(0, 1.05),
        colors=[metric_colors["success"], metric_colors["silent"], metric_colors["detect"]],
    )

    save_scatter(
        grouped, out_dir, agent_colors,
        x_col="token_usage_total",
        y_col="task_success",
        title="Reliability vs Token Cost",
        xlabel="Average Token Usage",
        ylabel="Task Success Rate",
        filename="10_tradeoff_tokens_vs_success.png",
    )

    save_scatter(
        grouped, out_dir, agent_colors,
        x_col="interaction_cost",
        y_col="task_success",
        title="Reliability vs Interaction Cost",
        xlabel="Average Interaction Cost",
        ylabel="Task Success Rate",
        filename="11_tradeoff_interaction_vs_success.png",
    )

    save_scatter(
        grouped, out_dir, agent_colors,
        x_col="token_usage_total",
        y_col="silent_failure_rate",
        title="Silent Failure vs Token Cost",
        xlabel="Average Token Usage",
        ylabel="Silent Failure Rate",
        filename="12_tradeoff_tokens_vs_silent_failure.png",
    )

    save_scatter(
        grouped, out_dir, agent_colors,
        x_col="interaction_cost",
        y_col="recovery_effectiveness",
        title="Recovery Effectiveness vs Interaction Cost",
        xlabel="Average Interaction Cost",
        ylabel="Recovery Effectiveness",
        filename="13_tradeoff_interaction_vs_recovery.png",
    )

    save_radar(grouped, agents, out_dir, agent_colors, filename="14_radar_reliability_summary.png")
    save_dashboard(grouped, agents, x, bar_colors, out_dir, filename="15_failurebench_results_dashboard.png")

    print(f"Saved all plots to: {out_dir}")


if __name__ == "__main__":
    main()