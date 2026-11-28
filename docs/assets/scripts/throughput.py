#!/usr/bin/env python3
"""Render throughput_depth_methods.png from the recorded 1 s FPS windows of run B.

usage: throughput.py FPS_RUN_DIR OUT.png

Plots the stored per-window values only; nothing is re-measured. The output mean of each arm is
checked against the run's summary.json.
"""
import csv
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import plt, BASE, CLUST, INPUT  # noqa: E402

ARMS = [("median", "3×3 Median Baseline", BASE), ("person_cluster", "Person-Depth Clustering", CLUST)]


def main(run_dir, out_path):
    summary = json.load(open(os.path.join(run_dir, "summary.json")))
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True, sharey=True)
    for ax, (key, title, col) in zip(axes, ARMS):
        rows = list(csv.DictReader(open(os.path.join(run_dir, f"{key}_fps_record_1s.csv"))))
        x = [float(r["elapsed_s"]) for r in rows]
        out = [float(r["output_fps"]) for r in rows]
        cam = [float(r["camera_fps"]) for r in rows]
        mean = st.mean(out)
        if round(mean, 3) != summary[key]["output_fps_mean"]:
            sys.exit(f"{key}: mean {mean:.3f} does not match summary.json {summary[key]['output_fps_mean']}")
        ax.plot(x, cam, color=INPUT, lw=1, label=f"Camera input (mean {st.mean(cam):.2f})")
        ax.plot(x, out, color=col, lw=1.3, marker="o", ms=2.2, label="Skeleton output, 1 s windows")
        ax.axhline(mean, color=col, lw=1.2, ls="--", label=f"Output mean {mean:.2f}")
        ax.set_title(title, loc="left")
        ax.set_ylabel("FPS")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="lower right", ncol=3, frameon=False, handlelength=1.6, columnspacing=1.0)
        print(f"{key}: windows {len(rows)}, output mean {mean:.3f} std {st.stdev(out):.3f}, "
              f"camera mean {st.mean(cam):.3f}")
    axes[0].set_xlim(0, 120)
    axes[0].set_ylim(24, 32)
    axes[1].set_xlabel("Time in 120 s recording (s)")
    fig.tight_layout(h_pad=1.2)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.08)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
