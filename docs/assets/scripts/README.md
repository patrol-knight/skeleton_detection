# Figure scripts

These scripts generate the figures in [`docs/assets/`](../) that
[`docs/skeleton_detection.md`](../../skeleton_detection.md) embeds. They only
plot or recompute stored results; they do not rerun inference or measurements.

**The raw inputs are not distributed with this repository.** The recordings,
per-frame results and experiment code listed below stay with the original
experiment data. The scripts cannot run without them.

## Environment

Python 3 with numpy and matplotlib. `repeatability.py` also needs `rosbag2_py`
and `realsense2_camera_msgs` to read the RGBD bag, unless `--t0-ns` is
given. The deployment image `skeleton_humble_dev` provides all of these. Run
from the repository root, and mount the input directories read-only:

```bash
docker run --rm -v "$PWD":/src -v <INPUT_ROOT>:/data:ro -w /src skeleton_humble_dev \
  bash -c 'source /opt/ros/humble/setup.bash && python3 -B docs/assets/scripts/<script>.py ...'
```

The figures use Arial, or Liberation Sans if Arial is missing (same
metrics), at 10 pt. Other fonts change the layout slightly.

## `throughput.py` → `throughput_depth_methods.png`

```bash
python3 docs/assets/scripts/throughput.py <FPS_RUN_DIR> docs/assets/throughput_depth_methods.png
```

| Input in `<FPS_RUN_DIR>` | Content |
|---|---|
| `median_fps_record_1s.csv`, `person_cluster_fps_record_1s.csv` | One row per 1 s window of the 120 s recording. Columns used: `elapsed_s` (s since recording start), `output_fps`, `camera_fps` |
| `summary.json` | `{arm: {"output_fps_mean": float, ...}}`; the script exits if its recomputed mean differs |

- `output_fps`: the change in the node's `frame_index` within a window,
  divided by the window's monotonic duration (1.000–1.010 s).
- `camera_fps`: the publish rate of the ZED depth `CameraInfo` in the same
  window.
- Each arm is a separate 120 s run.

## `repeatability.py` → `joint_repeatability_median.png`

```bash
python3 docs/assets/scripts/repeatability.py <STATIC_RUN_DIR> docs/assets/joint_repeatability_median.png
```

| Input in `<STATIC_RUN_DIR>` | Content |
|---|---|
| `frame_3d.jsonl` | One recorded `SkeletonFrame3D` per line: `header.sec`, `header.nanosec`, `persons[].person_id`, `persons[].joints_xyzc` (68 floats, `null` for NaN) |
| `input_rgbd/` | rosbag2 (sqlite3) of `/camera/camera/rgbd` (`realsense2_camera_msgs/msg/RGBD`); only the first message is read |

Definitions:
- $t_0$: the `header.stamp` of the first message in the bag (storage order).
- Sample population: official frames for `person_id` 101 with
  $5.0 \le (\texttt{header.stamp} - t_0)/10^9 \le 20.0$ s. That is 447 frames,
  100 % valid for both joints.
- Joints: COCO index 5 (left shoulder) and 9 (left wrist).
- Spread: population standard deviation about the window mean,
  $\sigma = \sqrt{\tfrac{1}{N}\sum_k (x_k - \bar x)^2}$, per axis.
- The plotted curves are $x_k - \bar x$. Stamp gaps over 40 ms are drawn as
  breaks.
- `--t0-ns <ns>` replaces the bag read with a given $t_0$.

## `depth_example.py` → `depth_method_example.png`

```bash
python3 docs/assets/scripts/depth_example.py <ABLATION_DIR> <CLUSTER_DIR> docs/assets/depth_method_example.png
```

| Input | Content |
|---|---|
| `<ABLATION_DIR>/recordings/rec_main/` | Recorded RGB-D sequence: `depth.bin` (float32 m, N × H × W), `rgb.bin`, `rgbd_index.csv`, `recording_summary.json`, `debug_frame.jsonl`, `frame3d.jsonl` |
| `<ABLATION_DIR>/results/per_frame_xyz.npz` | `t_rel` (s in the 60 s analysis segment), `kp` (N × 17 × 2 UV), `sc` (N × 17 confidence), `seq` (recording index), `XB` (N × 17 × 3, 3 × 3 median XYZ) |
| `<ABLATION_DIR>/events/events.json` | `events[]` with `id`, `j` (joint index) and `window` (`[start, end)` frame indices) |
| `<CLUSTER_DIR>/results/per_frame_d.npz` | `XD` (N × 17 × 3, person-depth clustering XYZ), `ZC` (N, person reference depth), `main_label` |
| `<ABLATION_DIR>/code/depthlib.py`, `<CLUSTER_DIR>/code/method_d.py` | Experiment code: recording loader and clustering method |

Definitions:
- Event E5 is the right ear (joint 4), frames 1202–1299 of the analysis
  segment.
- The selected frame is the one nearest t = 42.7036 s.
- Clustering parameters: 7 × 7 patch, $\sigma_{px} = 6$ px, $R = 1.5$ m,
  $\sigma_z = 0.2$ m, cluster span 0.20 m, ≥ 2 pixels,
  $S_{\mathrm{person}} \ge 0.01$.
- The script recomputes the selected frame's clusters and checks them
  against the stored Z.
- Shaded spans mark frames where the joint confidence is below 0.30; neither
  method samples depth there.
