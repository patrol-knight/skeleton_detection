# Skeleton Detection

ROS 2 Humble package that turns an aligned RGB-D stream into tracked,
per-joint 3D human skeletons in the camera optical frame. One process
(`iot_node`, node name `rtmo_node`) runs RTMO-M 2D pose estimation, BoT-SORT +
OSNet ReID tracking, per-joint depth sampling and pinhole deprojection. This
document describes version V2.1.

Historical development records for V2.0 and V2.1 are in [dev_log/](dev_log/).

## Contents

- [1. Interfaces](#1-interfaces)
- [2. Pipeline](#2-pipeline)
- [3. Algorithms](#3-algorithms)
- [4. Configuration](#4-configuration)
- [5. Deployment and launch](#5-deployment-and-launch)
- [6. Validation](#6-validation)
- [7. Known limitations](#7-known-limitations)

---

## 1. Interfaces

### Inputs (`input_mode`)

| Mode | Source | Depth | Intrinsics | Used by |
|---|---|---|---|---|
| `ros_camera` | `realsense2_camera_msgs/msg/RGBD` on `rgbd_topic` (default `/camera/camera/rgbd`) from an external driver | aligned to colour by the driver; `16UC1` (mm, scale 0.001) or `32FC1` (m, scale 1.0) | `rgb_camera_info.k` of the first message | deployment (`config/skeleton_detection_node.yaml`) |
| `realsense` | RealSense opened in-process (`pyrealsense2`), latest-frame-wins buffer | Z16 aligned with `rs.align(color)`; device depth scale | colour stream intrinsics | `config/rtmo_node_direct_realsense.yaml` |
| `ros_topic` | `sensor_msgs/Image` on `input_topic` | none | none | `config/offline_rtmo_node.yaml` (still-image regression with `image_publisher`) |

With the IoT stack, the RGBD topic comes from a ZED 2i through the IoT
`zed_adapter`: 854 × 480 `bgr8` + `32FC1`, ≈ 30 Hz, rectified images
(distortion coefficients 0).

`ros_camera` start-up checks are fatal (`RGBDInputError`, node exits). They
cover a malformed or degenerate `CameraInfo.k`, depth size ≠ colour size
(driver not aligning), an unsupported depth encoding, and missing RGBD fields.
Wrong depth is treated as worse than no output. A per-frame conversion error
skips only that frame.

### Outputs

| Topic | Type | QoS | Content |
|---|---|---|---|
| `/skeleton_detection/frame` | `patrolknight_msgs/SkeletonFrame3D` | reliable, depth 10 | **Official.** Tracked persons only (`person_id ≥ 0`); 17 × `[X, Y, Z, c]` per person; published every processed frame, also when empty |
| `/skeleton_detection/debug_frame` | `patrolknight_msgs/SkeletonFrame` | reliable, depth 10 | Legacy V2.0 message: all detections (including `-1`), bbox `[x, y, w, h]`, 17 × `[u, v, c]`, person `position` and Euclidean `depth`. `publish_debug_frame` |
| `/skeleton_detection/visualization_image` | `sensor_msgs/Image` `bgr8` | best-effort, depth 1 | 2D overlay drawn from the legacy persons, rate-limited (`visualization_fps`) and downscaled (424 × 240). `publish_visualization_image` |

All outputs of one input frame share one header, and the official and debug
frames share `frame_index`.

| Mode | `header.stamp` | `header.frame_id` |
|---|---|---|
| `ros_camera` | the driver's RGB image stamp (capture time), unchanged | the driver's frame id; if it is empty, `camera_frame_id` (default `camera_color_optical_frame`) |
| `realsense` | ROS clock time when the capture thread had received and aligned the frame set | `camera_frame_id` |
| `ros_topic` | the input image header, unchanged | the input image header, unchanged (no fallback) |

The publish time never replaces the stamp.

### `joints_xyzc` layout

$$
\texttt{joints\_xyzc}[4i : 4i+4] = [X_i, Y_i, Z_i, c_i], \qquad i = 0, \dots, 16 \text{ (COCO-17 order)}
$$

- Meters, colour camera optical frame: X right, Y down, Z forward. No TF or
  map transform is applied in this package.
- Missing XYZ is `NaN` (never 0). $`c_i`$, the RTMO joint confidence, is
  always present.
- Slots are never compacted: slot $i$ is joint $i$ even when NaN.
- `connections`: the 19 COCO edges flattened to 38 ints.

---

## 2. Pipeline

```mermaid
flowchart LR
    IN["RGB-D frame<br/>BGR + aligned depth<br/>+ intrinsics"]
    RTMO["RTMO-M<br/>score, bbox,<br/>17 x (u, v, c)"]
    TRK["BoT-SORT + OSNet ReID<br/>occlusion-aware<br/>person_id"]
    DEP["Joint depth<br/>gate c >= 0.30<br/>person_cluster<br/>(3x3 median reference)"]
    XYZ["Pinhole deprojection<br/>of each joint's (u, v)"]
    OFF["SkeletonFrame3D<br/>person_id >= 0"]
    LEG["SkeletonFrame (debug)<br/>bbox centre at median joint Z"]
    VIS["Overlay image"]

    IN --> RTMO --> TRK --> DEP --> XYZ --> OFF
    DEP --> LEG --> VIS
```

- RTMO, tracking and depth sampling each run **once per frame**. All outputs
  are built from that single result.
- Inference runs in the subscription callback with an RGBD queue depth of 1,
  so a slow frame drops stale input instead of building latency.
- A processing exception is logged and the frame dropped. A stubbed mmcv
  native op (`NotImplementedError`) is fatal.

---

## 3. Algorithms

### 3.1 RTMO-M 2D pose

- One bottom-up pass returns, per person, a score $s$, an unclipped `xyxy`
  box, and 17 COCO joints $`(u_i, v_i, c_i)`$ in original image pixels. There
  is no separate person detector.
  - Framework: MMPose 1.3.2.
  - Checkpoint: `rtmo-m_16xb16-600e_body7-640x640`.
- Detections with $s < 0.3$ (`person_score_threshold`) are dropped before
  tracking.
- The checkpoint's keypoint order is checked against COCO-17 at load time; a
  mismatch is fatal.

### 3.2 Tracking

`SkeletonTracker` wraps BoxMOT 19.0.0 BoT-SORT. It passes the detector boxes
and scores in, and BoxMOT's `det_ind` maps each track back to its skeleton.

$$
d_{\mathrm{IoU}} = 1 - \mathrm{IoU}, \qquad
\tilde d_{\mathrm{emb}} =
\begin{cases}
1, & d_{\mathrm{emb}} > \texttt{appearance\_thresh}\ (0.25) \ \lor\ d_{\mathrm{IoU}} > \texttt{proximity\_thresh}\ (0.7)\\
d_{\mathrm{emb}}, & \text{otherwise}
\end{cases}, \qquad
c = \min(d_{\mathrm{IoU}}, \tilde d_{\mathrm{emb}})
$$

- **ReID** (OSNet x0.25, MSMT17) runs every 2nd frame (`reid_interval = 2`,
  not a ROS parameter). With $\hat{\cdot}$ denoting L2 normalization, each new
  feature is normalized and blended into the track feature:
  $`f \leftarrow \widehat{0.9 f + 0.1 \hat f_{\mathrm{new}}}`$.
  - Tracks born on a skipped frame have no feature yet. A guard gives them a
    neutral appearance cost instead of letting BoxMOT crash.
- **`proximity_thresh` 0.7** (BoxMOT default 0.5) lets the appearance cost be
  used for pairs with IoU ≥ 0.3 instead of IoU ≥ 0.5. It was raised after the
  debug log showed strong appearance matches being discarded by the IoU gate
  at low overlap. Pairs below IoU 0.3, including the IoU ≈ 0.15 cases seen in
  that log, are still matched on IoU only.
- **Lost-track retention** is **165 processed frames**:
  `int(tracking_frame_rate / 30 · track_buffer)` = 55 / 30 · 90.
  - The limit counts tracker updates, not wall-clock time.
  - `tracking_frame_rate` defaults to 55, the processed rate of the RealSense
    direct path.
  - At an actual processing rate of 30 FPS, 165 frames is roughly 5.5 s; a
    lower rate makes it longer.
- **Occlusion-aware updates** (experimental; on in deployment):
  - A matched detection is classified OCCLUDED when its visible-joint ratio
    $`\lvert\{i : c_i \ge 0.30\}\rvert / 17 < 0.50`$.
  - An OCCLUDED match keeps the track alive but skips the Kalman measurement
    update and the ReID feature update, so a partial box does not corrupt
    velocity or appearance.
  - Box width is logged but not used, because people turning sideways caused
    false OCCLUDED classifications.
- `person_id` is the track id when BoT-SORT returns a confirmed track for the
  detection, else `-1`. The frame-local index is never published as an id.

### 3.3 Joint depth

All depth values are scaled to meters first. A sample is valid when it is
finite, $> 0$, and inside the optional `depth_min_m` / `depth_max_m` bounds
(disabled by default). Patches are centred on
$`(\mathrm{round}(u_i), \mathrm{round}(v_i))`$ and clipped at the image
border. A centre outside the image gives NaN.

**Confidence gate.** Joint $i$ reads depth only if $c_i$ is finite and
$`\mathrm{f32}(c_i) \ge \mathrm{f32}(\tau)`$, with
$`\tau = \texttt{depth\_keypoint\_score\_threshold} = 0.30`$. Gated-out joints
get NaN XYZ and keep $c_i$.

**Modes.** Two modes exist, selected by the code constant
`DEPTH_SAMPLING_METHOD` in `skeleton_detection/inference/depth_estimation.py`.
It is **not** a ROS parameter; changing it requires a code edit and an image
rebuild. The node logs the active mode at start-up, e.g.
`Joint depth sampling: person_cluster`.

| Mode | Role | Per-joint Z |
|---|---|---|
| `person_cluster` | **default** | 7 × 7 depth clustering scored by pixel proximity and agreement with the person's reference depth |
| `median` | original V2.1 method; always computed as the reference and fallback | median of the valid samples in the 3 × 3 patch |

**Reference (`median`).**

$$
Z_i^{B} = \mathrm{median}\left\lbrace z \in P_{3\times3}(u_i, v_i) \mid z \text{ valid} \right\rbrace
$$

**`person_cluster`.** Per person and frame:

1. Compute $Z^{B}$ for all gated joints.
2. Reference depth $z_c = \mathrm{median}$ of the valid $Z_i^{B}$. With fewer
   than 5 valid reference joints, the **whole person** uses $Z^{B}$.
3. For each gated joint, take the valid samples of the 7 × 7 patch. Group
   them by greedy fixed-span clustering:
   - Sort the depths and open a cluster at the smallest unassigned depth $d_0$.
   - Add every depth $\le d_0 + 0.20$ m, then repeat. Clusters never chain.
4. Score each cluster $k$ that has ≥ 2 pixels, using its median depth $z_k$:

$$
S_{\mathrm{pixel}} = \frac{\sum_{p \in k} w_p}{\sum_{p \in \mathrm{valid}} w_p},\quad
w_p = \exp\left(-\frac{\lVert p - (u_i, v_i)\rVert^2}{2\sigma_{px}^2}\right),\qquad
S_{\mathrm{person}} = \exp\left(-\frac{e^2}{2\sigma_z^2}\right),\quad e = \max(0, \lvert z_k - z_c\rvert - R)
$$

   - Constants: $`\sigma_{px} = 6`$ px, $`\sigma_z = 0.2`$ m, and $R = 1.5$ m
     (half-width of a camera-Z interval, not a 3D radius).
   - Clusters with $`S_{\mathrm{person}} < 0.01`$ are ineligible. This
     amounts to $`\lvert z_k - z_c\rvert \le 2.11`$ m.
5. $Z_i$ is the $z_k$ of the cluster with the highest
   $`S = S_{\mathrm{pixel}} S_{\mathrm{person}}`$. Ties go to more pixels, then
   the smaller depth.
   - With no eligible cluster, the **joint** is NaN.
   - The reference value is not substituted, and nothing is clamped or carried
     over from earlier frames.

**Rationale.** Around a person the patch is bimodal (body vs. background).
The 3 × 3 median takes the background value when background pixels outnumber
body pixels, e.g. an ear on the head silhouette reading a wall 7–8 m away.
The person term rejects clusters far from the person's depth, and the pixel
weight prefers the surface under the joint.

These constants are the final implementation's parameters. They were
evaluated on a single recording only (§6.4, §7).

### 3.4 Deprojection and the legacy person position

Each joint's own sub-pixel $`(u_i, v_i)`$ is lifted at its $Z_i$ with the
colour intrinsics $`f_x, f_y, c_x, c_y`$:

$$
X_i = \frac{(u_i - c_x)\,Z_i}{f_x}, \qquad Y_i = \frac{(v_i - c_y)\,Z_i}{f_y}
$$

The model is pinhole with lens distortion ignored. This suits rectified
input, such as the ZED stream with zero distortion coefficients. For an
unrectified stream, distortion is not corrected.

The debug message's person `position` reuses the same $Z_i$, so depth is not
sampled twice:
- $Z_p$ = median of the person's finite $Z_i$, taken from the active mode.
- The bbox is clipped to the image, and the centre of its visible part is
  deprojected at $Z_p$.
- `depth` = $`\lVert \texttt{position} \rVert_2`$, the Euclidean distance, not Z.

---

## 4. Configuration

Parameters live under `rtmo_node.ros__parameters` in the YAML passed with
`config:=`. The launch file has no per-parameter arguments.

| Key | Node default | `skeleton_detection_node.yaml` (deployment) | Effect |
|---|---|---|---|
| `input_mode` | `ros_topic` | `ros_camera` | input backend (§1) |
| `rgbd_topic` | `/camera/camera/rgbd` | same | `ros_camera` source |
| `camera_frame_id` | `camera_color_optical_frame` | — | `frame_id` in `realsense` mode; fallback for an empty driver `frame_id` |
| `output_topic` | `/skeleton_detection/frame` | same | official topic |
| `publish_debug_frame`, `debug_output_topic` | `true`, `/skeleton_detection/debug_frame` | same | legacy topic |
| `person_score_threshold` | 0.3 | — | RTMO person filter |
| `depth_keypoint_score_threshold` | 0.3 | 0.30 | joint depth gate τ |
| `depth_min_m`, `depth_max_m` | 0.0 | — | optional metric bounds; ≤ 0 disables |
| `enable_tracking` | `false` | `true` | required for any official persons |
| `with_reid` | `true` | `true` | OSNet appearance cue |
| `occlusion_aware_tracking` | `false` | `true` | §3.2 |
| `keypoint_visibility_threshold`, `visible_ratio_threshold` | 0.30, 0.50 | — | occlusion rule |
| `tracking_frame_rate` | 0 → 55 | — | scales BoT-SORT's lost-track retention |
| `track_buffer`, `proximity_thresh`, `appearance_thresh`, `match_thresh`, `track_high_thresh`, `new_track_thresh` | 90, 0.7, 0.25, 0.8, 0.5, 0.6 | — | BoT-SORT association |
| `cmc_method` | `none` | — | camera-motion compensation (static camera) |
| `publish_visualization_image` | `false` | `true` | overlay topic |
| `draw_person_xyz` | `false` | `true` | adds the legacy person XYZ to overlay labels |
| `visualization_fps`, `visualization_width` × `_height` | 10.0, 424 × 240 | — | overlay rate and size |
| `stats_log_period_sec` | 60.0 | — | periodic `skeleton_fps` / `rtmo_ms` / `track_ms` log line |

Constants that are **not** ROS parameters:

| Constant | Value | Location |
|---|---|---|
| `DEPTH_SAMPLING_METHOD` | `person_cluster` | `inference/depth_estimation.py` |
| Reference window (`DepthParams.window`) | 3 | `inference/depth_estimation.py` |
| `person_cluster` patch, $`\sigma_{px}`$, $R$, $`\sigma_z`$, min $`S_{\mathrm{person}}`$, cluster span, min cluster pixels, min reference joints | 7, 6 px, 1.5 m, 0.2 m, 0.01, 0.20 m, 2, 5 | `inference/depth_estimation.py` (range-checked at import) |
| `reid_interval` | 2 | `inference/person_tracking.py` |
| Depth scale | from the encoding (`16UC1` 0.001, `32FC1` 1.0) or the RealSense device | `input/` |

---

## 5. Deployment and launch

### Supported paths

| Path | Image | Config | Hardware |
|---|---|---|---|
| Standalone (this repository) | `docker/Dockerfile` (ROS 2 Humble, torch 2.14 / CUDA 13.0) | `config/skeleton_detection_node.yaml` | NVIDIA DGX Spark (GB10); all measurements in §6 are from this host |
| IoT stack `skeleton` service (this repository as a submodule) | `docker/Dockerfile`; on L4T hosts the IoT launcher selects `docker/Dockerfile.jetson_orin_nano` (L4T r36.5, torch 2.8 / CUDA 12.6) | the IoT stack's own `skeleton_detection.yaml` (same pipeline settings: `ros_camera`, tracking + ReID + occlusion-aware, overlay) | DGX Spark; Jetson Orin Nano (a build recipe and an image verification script exist; no Jetson measurements are reported here) |

- Both images use the same model assets: the RTMO-M config tracked in
  `models/rtmo/`, plus the RTMO-M and OSNet x0.25 MSMT17 checkpoints, which
  `docker/fetch_models.py` downloads and sha256-checks.
- Both images use MMPose 1.3.2 and BoxMOT 19.0.0.
- Package versions and their rationale are in
  [docker/PACKAGES.md](../docker/PACKAGES.md).

### Standalone launch

```bash
docker compose up --build    # from the repository root
```

- **Start the camera separately** through the IoT stack so it publishes
  `/camera/camera/rgbd`.
- **Rebuild after code changes.** The service sets both `build:` and
  `image: skeleton_humble_dev`.
  - Plain `docker compose up` builds only when no image with that tag exists;
    otherwise it reuses the existing image, whatever checkout it came from.
  - The package code, including code defaults such as
    `DEPTH_SAMPLING_METHOD`, is copied into the image at build time.
  - Only `config/skeleton_detection_node.yaml` is bind-mounted; edits to it
    apply on restart.
  - The `patrolknight_msgs` clone layer (`ARG PATROLKNIGHT_MSGS_REF=main`) is
    cached; use `docker compose build --no-cache` to pick up upstream message
    changes.
- **Check the active depth mode** in the start-up log
  (`Joint depth sampling: …`). This shows what the image actually runs,
  independent of the source checkout.
- **Container settings.** Host network and host IPC put the node on the same
  Fast DDS graph as the IoT containers, so the multi-MB RGBD frames can use
  shared memory. `ROS_DOMAIN_ID` is taken from the shell (default 0). The
  container needs a GPU (NVIDIA Container Toolkit), no device access and no
  display.
- **Run exactly one skeleton service** (standalone or IoT); otherwise two
  nodes publish on `/skeleton_detection/frame`.
- **Other configs.**
  - `rtmo_node_direct_realsense.yaml` opens a RealSense in-process and needs
    device access.
  - `offline_rtmo_node.yaml` + `ros2 run skeleton_detection image_publisher`
    run the still-image path.
  - Both ship with `enable_tracking: false`, so their official topic is
    always empty.

Expected start-up log (deployment config):

```text
RTMO-M loaded in ...s on <CUDA device>
ReID loaded in ...s
BoT-SORT ready (ReID every 2 frames, occlusion-aware (experimental))
Input: /camera/camera/rgbd (ros_camera)
Joint depth sampling: person_cluster
Output: /skeleton_detection/frame (SkeletonFrame3D), debug /skeleton_detection/debug_frame (SkeletonFrame), visualization ... @ 10.0 Hz
First RGBD frame: 854x480, depth 32FC1 aligned
```

---

## 6. Validation

The automated tests are in `test/`. The figures in §6.2–§6.4 are included in
[assets/](assets/), together with the scripts that generate them
([assets/scripts/README.md](assets/scripts/README.md)). The scripts require
external inputs that are not distributed with this repository: the raw
recordings, the stored per-frame results, and, for the depth example, the
upstream experiment code it imports. The full comparison videos are also not
included. The results are reported here with their test conditions. Linked
videos are qualitative demonstrations, not measured runs.

All live measurements share this setup:

| | |
|---|---|
| Compute | NVIDIA DGX Spark (GB10, `aarch64`), RTMO-M and OSNet on CUDA |
| Camera | ZED through the IoT stack, static: HD720 at 30 FPS, published as 854 × 480 `bgr8` + `32FC1`. The model (ZED 2i) is recorded for §6.2 run B and §6.4; the ZED depth mode (NEURAL_LIGHT) is verified for §6.4 only |
| Node | deployment config: tracking + ReID + occlusion-aware, τ = 0.30, debug frame and 10 Hz overlay on |

### 6.1 Automated tests

- **Purpose.** Check the interface contracts and algorithms without a camera,
  GPU or model.
- **Method.** pytest inside the deployment image (ROS, `patrolknight_msgs`,
  BoxMOT available):

```bash
docker run --rm -v "$PWD":/src:ro -w /src skeleton_humble_dev \
  python3 -m pytest -p no:anyio -p no:cacheprovider -q test/
```

| Area | Files |
|---|---|
| Per-joint depth: gate, 3 × 3 reference, `person_cluster` eligibility/fallback/tie-breaking, border and invalid samples, units, alignment | `test_joint_xyz.py`, `test_person_cluster_depth.py`, `test_person_depth.py`, `test_person_position.py` |
| RGBD input parsing and checks | `test_ros_camera_input.py` |
| Node output path (real `_on_rgbd` / `_process_frame`, stubbed RTMO and tracker): message schemas, one pass per frame, official vs debug persons, header handling, empty frames | `test_node_outputs.py` |
| Parameters, packaged YAML files, launch arguments | `test_node_config.py` |
| `person_id` contract, ReID interval, occlusion-aware state protection, association gates (real BoT-SORT) | `test_person_id.py`, `test_reid_interval.py`, `test_occlusion_tracking.py` |

- **Result.** The current suite (196 tests) passes in the deployment image
  with no skips.
- **Not covered:** RTMO inference and model loading, the RealSense SDK path,
  end-to-end launch, tracking accuracy on real video, and `person_cluster`
  through the node output path (the node-output tests use flat depth, where
  both modes agree).

### 6.2 Throughput

- **Purpose.** Show that the node keeps up with the 30 FPS camera.
- **Method.** Count published frames (`frame_index` deltas) against the input
  rate on the same receiver.

| Run | Conditions | Result |
|---|---|---|
| A | `median` depth, 1–3 people, 45 s | 29.80 Hz output from a 29.78 Hz input; no `frame_index` gaps |
| B | `median` vs `person_cluster`, separate 120 s runs back-to-back, 1–2 people | mean 29.71 vs 29.67 FPS (1 s windows, σ ≈ 0.66) at ≈ 29.85 Hz camera input: no measurable difference in output rate |

![Output FPS over two 120 s runs: 3×3 Median Baseline (mean 29.71) and Person-Depth Clustering (mean 29.67), each tracking the ≈ 29.9 FPS camera input](assets/throughput_depth_methods.png)

*Run B. Each panel is a separate 120 s run with 1–2 people in view. Output FPS
is the change in the node's `frame_index` per 1 s window, measured on a
separate receiver; camera input is the ZED depth `CameraInfo` publish rate.
DGX Spark (GB10), RTMO-M and OSNet on CUDA, BoT-SORT with ReID every 2nd
frame, ZED 2i HD720 at 30 FPS published as 854 × 480 RGB-D, debug frame and
10 Hz overlay on.*

- Node timing logs during these runs: RTMO 17.5–20 ms, tracking 0.2–3.5 ms
  per frame.
- **Interpretation.** With ≈ 30 FPS input the pipeline is camera-limited
  (≈ 23 ms of a 33 ms frame interval), so extra per-frame work is hidden while
  it fits in the slack. Similar throughput therefore does not establish equal
  computational cost, and the runs do not measure the maximum rate. Offline,
  single-threaded, `person_cluster` adds ≈ 0.62 ms per person over the 3 × 3
  median (≈ 0.2 ms).

### 6.3 Output consistency and repeatability

- **Purpose.** Check that the published XYZ matches its definition and
  measure frame-to-frame noise.
- **Method.**
  - Record the RGBD input and the official and debug topics, and join them on
    `header.stamp`.
  - Recompute joint XYZ from the recorded depth, debug UVs and `CameraInfo`.
  - For repeatability, one person stood still and the 15 s window was chosen
    before looking at XYZ: official frames with `header.stamp` 5.0–20.0 s
    after the first recorded RGBD stamp, one track throughout.
- Depth mode: `median` (3 × 3 median baseline).

| Check | Result |
|---|---|
| Official vs debug frames (run A) | 1341 pairs, equal `frame_index`, identical confidences; 0 gated-out joints with XYZ; 30 of 28,659 sampled joints NaN |
| Independent recompute (static run) | 12,519 finite joints, max \|difference\| 4.8 × 10⁻⁷ m, 0 NaN-pattern mismatches |
| Repeatability, one person at ≈ 2.6 m, 447 frames, 100 % valid | standard deviation over the window: Z 1.28 cm (left shoulder), 1.98 cm (left wrist); X, Y ≤ 1.0 cm |

![Left shoulder and left wrist X, Y and Z deviation from their window means over 15 s; Z spread is largest](assets/joint_repeatability_median.png)

*3 × 3 median baseline repeatability. Official `SkeletonFrame3D` output for
one standing person at ≈ 2.6 m, 447 frames in the window above; curves are
deviations from each joint's window mean, gaps are missing frames. Standard
deviation is the population value about the mean. This shows frame-to-frame
spread only; it is not absolute accuracy and does not evaluate
`person_cluster`.*

- **Interpretation.** This is repeatability, not accuracy: there is no
  ground truth.
- **Static-person demo.** [Skeleton Detection 2.1 on a static person](https://www.youtube.com/watch?v=CnM1x2A9-aA)
  (YouTube) shows the output qualitatively. It is not verified to be the
  recording analysed above.
- For static torso and limb joints, the two depth modes differ little: in
  §6.4's static segment, limb Z MAD was 5.5 mm (`median`) vs 5.3 mm
  (`person_cluster`).

### 6.4 Depth method evaluation

- **Purpose.** Choose the per-joint depth sampling method.
- **Recording.**
  - One person, mostly standing at ≈ 1.93 m; 75 s at 29.7 Hz.
  - The first 10 s was excluded as walk-in.
  - The 60 s analysis segment was split into a 40 s tune segment (including
    pose adjustments) and a 20 s static segment.
- **Method.**
  - Methods were evaluated offline on identical frames, using the node's own
    published 2D keypoints.
  - A *jump* is a frame-to-frame Z change > 10 cm.
  - The segment split was kept, but the data was analysed repeatedly, so the
    static segment is not an unseen test set.

**Earlier comparison** (limb joints): single centre pixel vs 3 × 3 median vs
a bone-length-scored variant.
- Static segment: no measurable difference (mean \|Δz\| difference
  +0.01 mm, 95 % CI −0.05…+0.05).
- The bone-length variant created a new knee error. The 3 × 3 median was
  kept, and bone-length scoring was not adopted.

**`person_cluster` vs 3 × 3 median** (all 17 joints, 60 s):

| Group | Segment | Jumps (median → person_cluster) | Note |
|---|---|---|---|
| face | tune (40 s) | 287 → 0 | 3 × 3 median often read the wall behind the head |
| face | static (20 s) | 24 → 0 | |
| limbs | tune (40 s) | 8 → 2 | partial improvement at elbow edges |
| limbs, torso | static (20 s) | 0 → 0 | Z MAD within 0.2 mm |

![Right-ear example: the 3×3 window lies mostly on the wall at about 7.8 m, while the selected 7×7 cluster lies on the head at about 1.9 m; over the event the baseline Z spikes to 7.3 and 7.8 m while Person-Depth Clustering stays near 1.95 m](assets/depth_method_example.png)

*Selected example from the offline comparison: both methods are applied to
the same recorded RGB-D sequence and the node's published 2D keypoints. Right
ear at t = 42.70 s of the analysis segment (static segment), keypoint
confidence 0.77, with the head against a wall ≈ 7–8 m away. (a, b) The 3 × 3
window has four valid samples, three of them on the wall, so the 3 × 3 Median
Baseline gives 7.84 m. Person-Depth Clustering selects the 16-pixel cluster
at 1.94 m; the person's reference depth is 1.96 m. (c) The same joint from
1 s before the first baseline spike to 1 s after the second. This illustrates the failure mode behind the face-jump
counts below; one example does not establish accuracy in other scenes.*

- Over the 60 s, 317 median jumps were removed and 0 new jumps introduced.
- Two joints became NaN where the ear's patch contained only wall, so there
  was no head depth to report.
- An ablation without the person term restored 117 face jumps. The face
  improvement comes from the person term; the limb change comes from the
  7 × 7 pixel weighting.
- In the production implementation, `person_cluster` output was float32
  bit-identical to the offline method on all 1783 analysed frames.

**Parameter search and its unmet eligibility rule.**
- The parameters were chosen by a staged one-factor search on the 40 s tune
  segment. The order was patch size and $`\sigma_{px}`$, then cluster span and
  minimum pixels, then $`\sigma_z`$ and minimum $`S_{\mathrm{person}}`$, then $R$.
- A configuration was to be eligible only if both held:
  1. New NaNs vs the 3 × 3 median ≤ 0.5 % of gated observations (limit ≈ 97).
  2. Observations where the 3 × 3 median was temporally stable (within 3 cm of
     its ±15-frame median) changed by > 5 cm or became NaN in ≤ 0.5 % of
     those observations (limit ≈ 91 of 18,286).
- The selected configuration met the first rule (2 new NaNs) but not the
  second: 100 stable observations changed.
- No configuration met both rules. The selection therefore fell back to the
  objective alone: fewest jumps.
- What this means:
  - The chosen parameters are the best of the searched set by jump count, not
    a configuration that passed the pre-set safety screen.
  - The stability proxy is partly invalid for face joints. Some "stable"
    median values were steadily on the background wall (e.g. an eye at 5.6 m),
    and moving them to the head counts as a change.
  - The two inspected face changes were corrections. About 280 on-body face
    changes, where `person_cluster` reads 10–15 cm nearer than the median,
    were not individually verified.
- $R$, $`\sigma_z`$ and the minimum $`S_{\mathrm{person}}`$ produced identical
  outputs over their tested values. The scene had no background between
  ≈ 0.8 m and ≈ 4 m from the person, so those terms were not exercised.

### 6.5 Earlier tracking demo

[Person tracking with BoT-SORT](https://youtu.be/WOKUJcaVQWg) (YouTube) is an
earlier tracking demo from development. It shows persistent track IDs
qualitatively, may not match the current tracking configuration, and does not
measure tracking accuracy (§7).

---

## 7. Known limitations

- **Narrow validation.** All measurements come from one host (DGX Spark), one
  static ZED camera at 854 × 480, and short runs with 1–3 people.
  - Depth-method results come from one single-person recording at ≈ 1.93 m,
    with no near background, occlusion or camera motion.
  - The `person_cluster` parameters did not pass the pre-set eligibility rule
    (§6.4).
  - Absolute 3D accuracy and tracking accuracy (ID switches, MOTA) were not
    measured. Jetson performance is not evaluated in the results reported
    here.
- **Depth edges.** The 0.20 m cluster span can absorb part of a depth ramp at
  limb edges; observed elbow events kept 5–7 cm of error. Depth quality also
  depends on the camera's depth mode, which this package does not control.
- **Hard-coded depth settings.** Changing the depth mode or its constants
  requires a code edit and an image rebuild.
- **Geometry.** Pinhole model without distortion correction; camera optical
  frame only; no temporal filtering; no anatomical consistency check between
  joints.
- **Tracking-gated output.** Persons appear on the official topic only once
  confirmed; `-1` detections are omitted (use the debug topic for raw
  detections).
  - A lost track is kept for 165 processed frames. That is ≈ 5.5 s at an
    actual 30 FPS and ≈ 3 s at the 55 FPS the default assumes; it is not a
    wall-clock timeout.
- **Message contract follows upstream.** The image clones `patrolknight_msgs`
  `main`, so an upstream change alters the output on the next uncached build.
- **Historical records.** The [dev_log/](dev_log/) files are kept unchanged.
  One relative link in `dev_log/Skeleton_Detection_V2.0.md` points to
  `../docker/PACKAGES.md`, which no longer resolves; the file is at
  [docker/PACKAGES.md](../docker/PACKAGES.md).
