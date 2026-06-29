"""Generate an ALFWorld-style scene diagram from FailureBench trace data."""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


def clean_obj_name(name: str) -> str:
    name = re.sub(r"_bar__.*", "", str(name or ""))
    return name.replace("_", " ").strip()


def find_trace(output_root: str, agent: str) -> Path:
    p = Path(output_root) / "traces" / f"{agent}_traces.jsonl"
    if p.exists():
        return p
    candidates = sorted((Path(output_root) / "traces").glob("*_traces.jsonl"))
    if not candidates:
        raise FileNotFoundError(f"No trace files found under {output_root}/traces")
    return candidates[0]


def pick_record(path: Path) -> dict:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in records:
        if r.get("failure_injected") and r.get("failure_type") == "actuation":
            return r
    for r in records:
        if r.get("failure_injected"):
            return r
    return records[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_root", default="outputs", help="FailureBench output folder")
    ap.add_argument("--agent", default="reflect", help="agent trace to visualize")
    args = ap.parse_args()

    out_dir = Path(args.output_root) / "scene_visuals"
    out_dir.mkdir(parents=True, exist_ok=True)
    record = pick_record(find_trace(args.output_root, args.agent))

    goal = record.get("goal", "Unknown goal")
    intended = record.get("intended_action", "")
    actual = record.get("actual_action", "")
    ftype = record.get("failure_type") or "none"

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.add_patch(Rectangle((0, 0), 10, 6, fill=False, linewidth=2))
    ax.text(5, 6.25, "ALFWorld Simulated Robotic Task Scene", ha="center", fontsize=16, fontweight="bold")

    furniture = {
        "BED": (0.7, 3.6, 2.2, 1.4),
        "DESK": (6.4, 3.4, 2.6, 1.4),
        "SHELF": (0.7, 0.6, 2.1, 1.2),
        "GARBAGECAN": (8.0, 0.7, 1.0, 1.0),
    }
    for name, (x, y, w, h) in furniture.items():
        ax.add_patch(Rectangle((x, y), w, h, alpha=0.18, linewidth=1.5))
        ax.text(x + w/2, y + h/2, name, ha="center", va="center", fontsize=12, fontweight="bold")

    for i, item in enumerate(["pencil", "desklamp", "laptop", "keychain"]):
        ax.text(6.75 + (i % 2) * 1.15, 4.25 - (i // 2) * 0.45, f"• {item}", fontsize=10)
    for i, item in enumerate(["book", "pillow", "cellphone"]):
        ax.text(0.95, 4.55 - i * 0.35, f"• {item}", fontsize=10)

    ax.scatter([5], [2.9], s=520)
    ax.text(5, 2.9, "Agent", ha="center", va="center", fontsize=10, color="white", fontweight="bold")
    ax.add_patch(FancyArrowPatch((5.25, 3.05), (7.3, 3.85), arrowstyle="->", mutation_scale=20, linewidth=2))
    ax.text(5.95, 3.58, "Intended", fontsize=11, fontweight="bold")
    if actual and actual != intended:
        ax.add_patch(FancyArrowPatch((4.75, 3.05), (1.8, 4.05), arrowstyle="->", mutation_scale=20, linewidth=2, linestyle="--"))
        ax.text(2.45, 3.28, "Actual after failure", fontsize=11, fontweight="bold")

    info = (
        f"Task goal:\n{goal}\n\n"
        f"Intended action:\n{intended}\n\n"
        f"Actual action:\n{actual}\n\n"
        f"Failure type: {ftype}\n"
        f"Detected: {record.get('failure_detected')}\n"
        f"Silent failure: {record.get('silent_failure')}\n"
        f"Recovery attempted: {record.get('recovery_attempted')}"
    )
    ax.text(10.35, 5.6, info, fontsize=10, va="top", bbox=dict(boxstyle="round", alpha=0.15))
    ax.text(5, -0.45, "Generated from real/mock FailureBench trace data; this is a diagram, not an AI2-THOR render.", ha="center", fontsize=10)
    ax.set_xlim(-0.3, 14.5)
    ax.set_ylim(-0.7, 6.6)
    ax.axis("off")
    save_path = out_dir / "alfworld_robotic_scene_diagram.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=250, bbox_inches="tight")
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    main()
