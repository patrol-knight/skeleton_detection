#!/usr/bin/env python3
"""Render joint_repeatability_median.png (3x3 median baseline, static person).

usage: repeatability.py STATIC_RUN_DIR OUT.png [--t0-ns NS]

Window: official frames whose header.stamp is 5.0-20.0 s (inclusive) after t0, for person_id 101.
t0 is the header stamp of the first message in the recorded RGBD bag (STATIC_RUN_DIR/input_rgbd),
read with rosbag2_py; pass --t0-ns to skip reading the bag.
Spread: population standard deviation about the window mean (numpy std, ddof=0).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import plt, BASE, CLUST  # noqa: E402

PERSON_ID = 101
WINDOW_S = (5.0, 20.0)
GAP_S = 0.040  # longer stamp gaps are drawn as breaks (missing frames)
JOINTS = [(5, "Left shoulder", BASE), (9, "Left wrist", CLUST)]  # COCO-17 indices


def first_rgbd_header_stamp(bag_dir):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from realsense2_camera_msgs.msg import RGBD

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag_dir, storage_id="sqlite3"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    _, data, _ = reader.read_next()
    stamp = deserialize_message(data, RGBD).header.stamp
    return stamp.sec * 10**9 + stamp.nanosec


def load_track(path):
    stamps, joints = [], []
    for line in open(path):
        frame = json.loads(line)
        for person in frame["persons"]:
            if person["person_id"] == PERSON_ID:
                stamps.append(frame["header"]["sec"] * 10**9 + frame["header"]["nanosec"])
                joints.append(np.array(person["joints_xyzc"], float).reshape(17, 4)[:, :3])
    return np.array(stamps), np.array(joints)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("out")
    ap.add_argument("--t0-ns", type=int)
    a = ap.parse_args()
    t0 = a.t0_ns if a.t0_ns is not None else first_rgbd_header_stamp(os.path.join(a.run_dir, "input_rgbd"))
    stamps, xyz = load_track(os.path.join(a.run_dir, "frame_3d.jsonl"))
    t = (stamps - t0) / 1e9
    keep = (t >= WINDOW_S[0]) & (t <= WINDOW_S[1])
    t, xyz = t[keep] - WINDOW_S[0], xyz[keep]
    if not np.isfinite(xyz[:, [j for j, _, _ in JOINTS]]).all():
        sys.exit("selected joints have NaN XYZ in the window")
    print(f"t0 {t0} ns, frames {keep.sum()}, gaps > {GAP_S * 1000:.0f} ms: {int((np.diff(t) > GAP_S).sum())}")

    fig, axes = plt.subplots(3, 1, figsize=(8, 6.4), sharex=True, sharey=True)
    for a_idx, (ax, name) in enumerate(zip(axes, "XYZ")):
        parts = []
        for j, label, col in JOINTS:
            x = xyz[:, j, a_idx]
            sd = x.std() * 100
            dev = np.where(np.r_[False, np.diff(t) > GAP_S], np.nan, (x - x.mean()) * 100)
            ax.plot(t, dev, color=col, lw=1.1, label=label)
            parts.append(f"{label.split()[1]} {sd:.2f} cm")
            print(f"{label} {name}: mean {x.mean():.3f} m, std {sd:.3f} cm")
        ax.axhline(0, color="#777777", lw=0.8)
        ax.set_title(f"{name}   (std: " + ", ".join(parts) + ")", loc="left")
        ax.set_ylabel(f"{name} − mean (cm)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(loc="upper left", ncol=2, frameon=False)
    axes[0].set_xlim(0, WINDOW_S[1] - WINDOW_S[0])
    axes[0].set_ylim(-7, 9)
    axes[-1].set_xlabel("Time in the 15 s static window (s)")
    fig.tight_layout(h_pad=1.0)
    fig.savefig(a.out, bbox_inches="tight", pad_inches=0.08)


if __name__ == "__main__":
    main()
