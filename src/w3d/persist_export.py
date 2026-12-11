"""Export trajectories + label grids as a PERSIST-format dataset.

PERSIST then trains unmodified on any environment / any label variant: we only swap the source of
`voxel_classes/<sha>.npz` (and, for pose=est variants, the camera fields).

Field formulas mirror third_party/PERSIST/dataset_toolkits/generate_raw_data.py and were checked
against PERSIST-team/persist-eval-sample (tests/test_persist_export.py):
- coordinates in voxel units, voxel k centred at integer k  -> cam_pos = C / voxel_size - 0.5
- cam_pos_local = (cam_pos - (obs_voxel_center - 0.5)) / dims
- extrinsics_* = OpenCV look-at w2c with up = +z; intrinsics normalised; fov in radians.
- actions: multi-discrete columns with cardinality 2 stay one bit, others become one-hot; the
  result is the bool matrix PERSIST's action embedder consumes (Luanti: 23 bits).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from w3d.geometry import look_at_w2c
from w3d.schema import LabelClasses, Trajectory

# Bump when the on-disk layout changes; part of the export cache key, so every node re-exports.
FORMAT = 2  # 2: voxel_classes/*.npz carries cropped_voxel (camera trainer input)

# PERSIST's camera model conditions on the voxels around the agent: `_compute_cropped_voxels` in
# dataset_toolkits/process_mt_data.py takes the central crop of each frame's grid (the grid is
# agent-centred, see `origin: agent` in dataset_params.json). Same default shape as PERSIST.
CROPPED_VOXEL_SHAPE = (4, 4, 4)


def cropped_voxel(labels: np.ndarray, shape=CROPPED_VOXEL_SHAPE) -> np.ndarray:
    """Central `shape` crop of every frame of `labels` (T, X, Y, Z), as PERSIST's preprocessing."""
    dims = np.array(labels.shape[1:])
    lo = (dims - np.array(shape)) // 2
    hi = dims - lo
    return labels[..., lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]


def action_bits(traj: Trajectory) -> np.ndarray:
    cols = []
    for j, card in enumerate(traj.action_spec.cardinalities):
        a = traj.actions[:, j]
        cols.append(a[:, None].astype(bool) if card == 2 else np.eye(card, dtype=bool)[a])
    return np.concatenate(cols, 1)


def camera_fields(
    w2c: np.ndarray, K: np.ndarray, hw, origin: np.ndarray, dims, voxel_size: float
) -> dict:
    H, W = hw
    dims = np.asarray(dims)
    c2w = np.linalg.inv(w2c)
    cam_pos = c2w[:, :3, 3] / voxel_size - 0.5
    cam_dir = c2w[:, :3, 2]
    center = (origin + dims // 2).astype(np.int64)
    cam_pos_local = (cam_pos - (center - 0.5)) / dims

    def look(pos):
        return np.stack([look_at_w2c(p, p + d) for p, d in zip(pos, cam_dir, strict=True)])

    Kn = K.copy()
    Kn[:, 0] /= W
    Kn[:, 1] /= H
    return {
        "cam_pos": cam_pos,
        "cam_dir": cam_dir,
        "obs_voxel_center": center,
        "cam_pos_local": cam_pos_local,
        "extrinsics_global": look(cam_pos).astype(np.float32),
        "extrinsics_local": look(cam_pos_local).astype(np.float32),
        "intrinsics": Kn.astype(np.float32),
        "fov_x": 2 * np.arctan(W / (2 * K[:, 0, 0])),
        "fov_y": 2 * np.arctan(H / (2 * K[:, 1, 1])),
    }


def export(
    trajs_and_labels,
    out: Path,
    num_classes: int,
    dims,
    val_fraction: float = 0.05,
    dt: float = 0.04,
) -> None:
    """`trajs_and_labels`: iterable of (Trajectory, labels (T,X,Y,Z), origin (T,3), cameras dict)."""
    import imageio.v3 as iio

    out.mkdir(parents=True, exist_ok=True)
    (out / "voxel_classes").mkdir(exist_ok=True)
    rows = []
    for traj, labels, origin, cams in trajs_and_labels:
        sha = traj.episode_id
        lp = f"raw/{traj.env}/{sha}"
        (out / lp).mkdir(parents=True, exist_ok=True)
        T = traj.T
        fields = camera_fields(
            cams["w2c"], traj.K, traj.rgb.shape[1:3], origin, dims, traj.voxel_size
        )
        np.savez_compressed(
            out / lp / "data.npz", action=action_bits(traj), dt_minetest=np.full(T, dt), **fields
        )
        # same writer settings as PERSIST's generate_raw_data.py; macro_block_size=1 keeps the
        # frame size exact (the ffmpeg default pads height to a multiple of 16: 360 -> 368)
        iio.imwrite(
            out / lp / "rgb.mp4",
            traj.rgb,
            fps=int(round(1 / dt)),
            codec="libx264",
            quality=10,
            macro_block_size=1,
        )
        labels = labels.astype(np.int16)
        np.savez_compressed(
            out / "voxel_classes" / f"{sha}.npz",
            node_classes=labels,
            cropped_voxel=cropped_voxel(labels),
        )
        rows.append({"sha256": sha, "local_path": lp})
    rng = np.random.default_rng(0)
    # keep >= 1 training episode unless the whole export is meant as a validation/test set
    n_val = (
        len(rows)
        if val_fraction >= 1
        else min(max(1, int(len(rows) * val_fraction)), len(rows) - 1)
    )
    val = set(rng.choice(len(rows), n_val, replace=False).tolist()) if rows else set()
    with open(out / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(
            f,
            [
                "sha256",
                "local_path",
                "preprocessed",
                "level_quality_score",
                "voxelized",
                "pixel_latent_generated",
                "voxel_latent_generated",
                "validation_set",
            ],
        )
        w.writeheader()
        for i, r in enumerate(rows):
            w.writerow(
                {
                    **r,
                    "preprocessed": True,
                    "level_quality_score": 10,
                    "voxelized": True,
                    "pixel_latent_generated": False,
                    "voxel_latent_generated": False,
                    "validation_set": i in val,
                }
            )
    # classdict: one pseudo (node, param) pair per LabelClasses id so vocab_size == num_classes
    (out / "mt_voxel_classdict.json").write_text(
        json.dumps({"node_classes": {str(i): [i, 0] for i in range(num_classes)}})
    )
    d = [int(x) for x in dims]
    (out / "dataset_params.json").write_text(
        json.dumps(
            {
                "voxel_info": {
                    "dims": d,
                    "xyz": "ENU",
                    "origin": "agent",
                    "origin_idx": [x // 2 for x in d],
                    "active_voxel_preprocessing": {
                        "empty_space_node_ids": [],
                        "crop": {"left": [0, 0, 0], "right": d},
                        "pad": False,
                        "scale": False,
                    },
                    "extrinsics_key": "extrinsics_local",
                },
                "w3d": {
                    "label_classes": {
                        "FREE": LabelClasses.FREE,
                        "UNKNOWN": LabelClasses.UNKNOWN,
                        "OCC_UNLABELED": LabelClasses.OCC_UNLABELED,
                        "FIRST_SEMANTIC": LabelClasses.FIRST_SEMANTIC,
                    },
                    "num_classes": num_classes,
                },
            },
            indent=1,
        )
    )
