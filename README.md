# Skeleton Detection

ROS 2 Humble node (`iot_node`, node name `rtmo_node`) for real-time
multi-person skeletons. It runs RTMO-M 2D pose, BoT-SORT + OSNet ReID
tracking, and computes per-joint 3D positions from an aligned RGB-D stream.
Images are provided for NVIDIA DGX Spark and, through the IoT stack, Jetson
Orin Nano. Reported measurements are from a DGX Spark; Jetson performance is
not evaluated in the results reported here.

| Topic | Type | Role |
|---|---|---|
| `/skeleton_detection/frame` | `patrolknight_msgs/SkeletonFrame3D` | official: tracked persons, 17 joints × `[X, Y, Z, conf]` in the camera optical frame |
| `/skeleton_detection/debug_frame` | `patrolknight_msgs/SkeletonFrame` | legacy V2.0 message (UV joints, bbox, person position) |
| `/skeleton_detection/visualization_image` | `sensor_msgs/Image` | 2D overlay |

## Demo

[![Video: skeleton overlay on a person walking outdoors toward the camera, labelled with track ID, score, depth and XYZ](docs/assets/demo_preview.jpg)](https://www.youtube.com/watch?v=J7ZIMEoXGQA)

[Outdoor skeleton detection demo](https://www.youtube.com/watch?v=J7ZIMEoXGQA)
(YouTube): Outdoor demonstration showing skeleton overlays, person IDs, and
estimated person positions.

## Pipeline

```mermaid
flowchart LR
    IN["RGB-D frame<br/>colour + aligned depth<br/>+ CameraInfo"]
    RTMO["RTMO-M<br/>17 COCO joints<br/>(u, v, c) + bbox + score"]
    FLT["Person filter<br/>score >= 0.3"]
    TRK["BoT-SORT + OSNet ReID<br/>persistent person_id"]
    GATE["Joint gate<br/>c >= 0.30"]
    DEP["Person-depth clustering<br/>7x7 patch, 3x3-median reference<br/>joint Z"]
    XYZ["Pinhole deprojection<br/>joint X, Y, Z"]
    OUT["SkeletonFrame3D<br/>/skeleton_detection/frame"]
    DBG["SkeletonFrame + overlay<br/>debug_frame, visualization_image"]

    IN --> RTMO --> FLT --> TRK --> GATE --> DEP --> XYZ --> OUT
    XYZ --> DBG
```

RTMO and tracking run once per frame; all outputs reuse that result.

- **RTMO-M.** One bottom-up network pass returns, per person, a score $`s`$,
  a box, and 17 COCO joints with pixel position $`(u_i, v_i)`$ and confidence
  $`c_i`$. No separate person detector.
- **Person filter.** Detections with $`s < 0.3`$ (`person_score_threshold`)
  are dropped before tracking and never published.
- **BoT-SORT + ReID.** A Kalman filter predicts each track's box; tracks and
  detections are matched by the cheaper of IoU distance and OSNet appearance
  distance, solved as an assignment problem:

$$
  \begin{aligned}
  d_{\mathrm{IoU}} &= 1 - \mathrm{IoU} \\
  \tilde{d}_{\mathrm{emb}} &=
  \begin{cases}
  1, & d_{\mathrm{emb}} > 0.25 \text{ or } d_{\mathrm{IoU}} > 0.7 \\
  d_{\mathrm{emb}}, & \text{otherwise}
  \end{cases} \\
  c &= \min(d_{\mathrm{IoU}}, \tilde{d}_{\mathrm{emb}})
  \end{aligned}
$$

  - ReID features are extracted every second frame, L2-normalized, and
    smoothed per track as
    $`f \leftarrow \mathrm{normalize}(0.9 f + 0.1 f_{\mathrm{new}})`$.
  - A lost track is kept for $`\lfloor 55/30 \cdot 90 \rfloor = 165`$
    processed frames.
  - In the deployment config, a match with fewer than half its joints visible
    ($`c_i \ge 0.30`$) is treated as occluded: it keeps the track alive but
    does not update the Kalman state or the ReID feature.
  - Only tracked persons ($`\texttt{person\_id} \ge 0`$) reach the official
    topic.
- **Joint gate.** Only joints with $`c_i \ge 0.30`$
  (`depth_keypoint_score_threshold`) read depth; the others get NaN XYZ but
  keep their confidence.
- **Depth (`person_cluster`, default).**
  1. **Reference.** Each gated joint gets a 3×3-median depth over valid samples
     (finite, > 0). The median of these is the person's reference depth.
  2. **Clustering.** The joint's 7×7 patch is grouped into depth clusters.
     Each cluster is scored by its pixel proximity to the joint and its
     agreement with the person's reference depth; the highest-scoring eligible
     cluster gives the joint's Z.
  3. **Invalid or fallback.**
     - With no eligible cluster, the joint is NaN.
     - With fewer than 5 valid reference joints, the whole person uses the
       3×3 median.
  - In the single-person evaluation recording, this removed most 3×3-median
    jumps to the background at silhouette edges (mainly face joints).
  - The full scoring equations, constants and evaluation are in the
    [documentation](docs/skeleton_detection.md#33-joint-depth).
  - The mode is the code constant `DEPTH_SAMPLING_METHOD`, not a ROS
    parameter; `"median"` uses the 3×3 median for every joint.
- **Deprojection.** The joint's own pixel is lifted into the camera optical
  frame (X right, Y down, Z forward, meters) with the colour intrinsics
  (pinhole, no distortion correction; intended for rectified input):

$$
  X_i = \frac{(u_i - c_x)\,Z_i}{f_x},
  \qquad
  Y_i = \frac{(v_i - c_y)\,Z_i}{f_y}
$$

  and packed as `joints_xyzc[4i : 4i+4] = [X_i, Y_i, Z_i, c_i]` for COCO
  joint $`i = 0..16`$ (68 floats per person).

## Launch

```bash
docker compose up --build
```

- Plain `docker compose up` reuses an existing `skeleton_humble_dev` image
  even if it was built from an older checkout. Only the YAML config is mounted,
  so code and code defaults (e.g. the depth mode) change only after a rebuild.
  The start-up line `Joint depth sampling: …` shows what the image runs.
- Start the camera separately through the IoT stack so it publishes
  `/camera/camera/rgbd`.

## Documentation

- [Skeleton Detection](docs/skeleton_detection.md): current implementation:
  interfaces, algorithms, configuration, deployment, validation, limitations
- [docs/dev_log/](docs/dev_log/): historical development records (V2.0,
  V2.1), not maintained
