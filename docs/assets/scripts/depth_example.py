#!/usr/bin/env python3
"""Render depth_method_example.png: event E5 (right ear, t = 42.70 s) of the offline depth-method comparison.

usage: depth_example.py ABLATION_DIR CLUSTER_DIR OUT.png

Both methods were computed offline on the same recorded RGB-D sequence. The 3x3 median, person-depth
clustering and reference-depth series are read from the stored results; the selected frame's
cluster detail is recomputed with the experiment's own method_d.joint_d and must equal the stored Z.
"""
import json
import os
import sys

import numpy as np

ABL, CLU, OUT = sys.argv[1:4] if len(sys.argv) == 4 else sys.exit(__doc__)
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(ABL, "code"), os.path.join(CLU, "code")]
from figstyle import plt, BASE, CLUST, REF  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import depthlib as DL  # noqa: E402  (experiment code: recording loader, joint names)
import method_d as MD  # noqa: E402  (experiment code: person-depth clustering)

EVENT_ID, EVENT_T = "E5", 42.7036          # t in the 60 s analysis segment (static segment starts at 40 s)
GATE = 0.30
PARAMS = MD.DParams(window=7, sigma_px=6.0, B=1.5, sigma_z=0.2, tol=0.2, min_support=2, sp_min=0.01)
DEPTH_RANGE = (1.5, 8.5)                   # colour and Z axis range, metres

f = np.load(os.path.join(ABL, "results", "per_frame_xyz.npz"))
d = np.load(os.path.join(CLU, "results", "per_frame_d.npz"))
assert str(d["main_label"]) == PARAMS.label(), d["main_label"]
t, kp, sc, seq, XB = f["t_rel"], f["kp"], f["sc"], f["seq"], f["XB"]
XD, ZC = d["XD"], d["ZC"]
ev = next(e for e in json.load(open(os.path.join(ABL, "events", "events.json")))["events"] if e["id"] == EVENT_ID)
j, (lo, hi) = ev["j"], ev["window"]
i = int(np.argmin(np.abs(t - EVENT_T)))
rec = DL.load_recording(os.path.join(ABL, "recordings", "rec_main"))
dep = np.asarray(rec.depth[seq[i]], np.float64)
u, v = float(kp[i, j, 0]), float(kp[i, j, 1])
zd, _, det = MD.joint_d(dep, u, v, ZC[i], PARAMS, detail=True)
assert np.isclose(zd, XD[i, j, 2], atol=1e-5), (zd, XD[i, j, 2])
print(f"frame {i} t={t[i]:.3f} s {DL.NAMES[j]} conf {sc[i, j]:.2f}: 3x3 median {XB[i, j, 2]:.3f} m, "
      f"clustering {zd:.3f} m, reference {ZC[i]:.3f} m")

cr, cc = int(round(v)), int(round(u))
norm, cmap = Normalize(*DEPTH_RANGE), plt.get_cmap("viridis").copy()
cmap.set_bad("#d9d9d9")
fig = plt.figure(figsize=(9, 6.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], width_ratios=[1, 1, 0.045], hspace=0.30, wspace=0.12)


def valid(a):
    a = a.copy()
    a[~(np.isfinite(a) & (a > 0))] = np.nan
    return a


# (a) depth crop around the joint
ax = fig.add_subplot(gs[0, 0])
C = 30
im = ax.imshow(valid(dep[cr - C:cr + C + 1, cc - C:cc + C + 1]), cmap=cmap, norm=norm,
               extent=(cc - C - .5, cc + C + .5, cr + C + .5, cr - C - .5))
ax.add_patch(Rectangle((cc - 3.5, cr - 3.5), 7, 7, fill=False, ec="white", lw=1.6, ls="--"))
ax.add_patch(Rectangle((cc - 1.5, cr - 1.5), 3, 3, fill=False, ec="white", lw=1.6))
ax.plot(u, v, "+", color="#e8202a", ms=11, mew=2)
ax.set_title("(a) Depth near the right-ear keypoint\nsolid: 3×3 window; dashed: 7×7 patch")
ax.set_xticks([])
ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(True)

# (b) 7x7 patch values; outlined cells = selected cluster
ax = fig.add_subplot(gs[0, 1])
h = 3
patch = valid(dep[cr - h:cr + h + 1, cc - h:cc + h + 1])
ax.imshow(patch, cmap=cmap, norm=norm, extent=(-h - .5, h + .5, h + .5, -h - .5))
chosen = {(r - cr, c - cc) for r, c, lab in zip(det["rows"], det["cols"], det["label"]) if lab == det["chosen"]}
for dy in range(-h, h + 1):
    for dx in range(-h, h + 1):
        z = patch[dy + h, dx + h]
        if np.isfinite(z):
            ax.text(dx, dy, f"{z:.1f}", ha="center", va="center", color="black" if norm(z) > 0.55 else "white")
        else:
            ax.text(dx, dy, "–", ha="center", va="center", color="#555555")
        if (dy, dx) in chosen:
            ax.add_patch(Rectangle((dx - .5, dy - .5), 1, 1, fill=False, ec=CLUST, lw=2.2))
ax.add_patch(Rectangle((-1.5, -1.5), 3, 3, fill=False, ec="white", lw=2.4))
ax.set_title("(b) 7×7 patch depth (m)\nwhite: 3×3 window; orange: selected cluster")
ax.set_xticks([])
ax.set_yticks([])
fig.colorbar(im, cax=fig.add_subplot(gs[0, 2])).set_label("Depth (m); grey = invalid")

# (c) Z(t) over the event window; shaded spans = joint below the confidence gate
ax = fig.add_subplot(gs[1, :2])
w = np.arange(lo, hi)
tw = t[w]
below = sc[w, j] < GATE
for a, b in zip(tw[:-1][below[:-1]], tw[1:][below[:-1]]):
    ax.axvspan(a, b, color="#ececec", lw=0)
ax.plot(tw, XB[w, j, 2], color=BASE, lw=1.6, marker="o", ms=3, label="3×3 Median Baseline")
ax.plot(tw, XD[w, j, 2], color=CLUST, lw=1.6, marker="o", ms=3, label="Person-Depth Clustering")
ax.plot(tw, ZC[w], color=REF, lw=1, ls=":", label="Person reference depth")
ax.axvline(t[i], color="#e8202a", lw=1, ls="--")
ax.set_ylim(*DEPTH_RANGE)
ax.set_xlim(tw[0], tw[-1])
ax.set_xlabel("Time in the 60 s analysis segment (s); static segment starts at 40 s")
ax.set_ylabel("Right-ear Z (m)")
ax.set_title("(c) Right-ear Z over the event; shaded: keypoint confidence < 0.30, not sampled")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.08)
