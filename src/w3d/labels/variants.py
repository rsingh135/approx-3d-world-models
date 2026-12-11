"""Build per-timestep 3D label grids for one trajectory from a label spec.

A label spec (from experiment.yaml `label:`) says where each ingredient comes from:

    geometry:  gt_grid | fused | none # complete engine grid, fusion of observed depth, or no 3D
                                      # at all (every voxel UNKNOWN: the matched-compute no3d baseline)
    depth:     {backend: gt|gt_noise|da3|vggt_omega, ...kwargs}
    pose:      gt | est               # camera source for fusion (est = from depth backend)
    semantics: gt | dino | none
    semantics_scope: all | observed   # gt_grid only: label every voxel, or only voxels seen in images
    fusion:    {past: int|null, future: int, stride: int, carve: bool}
    scale_align: path | oracle_depth   # GT-pose rungs: scale from the camera path (default) or,
                                       # as a diagnostic upper bound, per-frame median GT/est depth
    depth_mask:  {conf_drop: q, edge_rel: r}   # drop low-confidence pixels / far side of depth steps
    sky_mask:    {backend: da3, far: 80}      # drop pixels a second estimator puts beyond `far` m
                                               # (LoopMap gives sky a finite depth inside the map)
    pose_backend: {backend: ..., ...}          # pose=est rungs: poses from this estimator instead
                                               # (Sim3-aligned to the GT path), e.g. GT depth + DA3 pose
    pose_align:  sim3                          # pose=est rungs: remove the estimator's gauge first
    cameras:     gt | est             # pose=est rungs: camera conditioning and grid placement written
                                      # to the training export. `gt` (default) keeps the conditioning
                                      # identical on every rung (RESEARCH.md rule 1: only the labels
                                      # change), so pose error shows up as misplaced voxels. `est`
                                      # trains and evaluates on the estimator's own cameras.

Presets V0..V5 encode the proposal's ladder; new rungs are just new specs.
"""

from __future__ import annotations

import copy
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from w3d.geometry import FrameObs, fuse_sequence, observe_frame
from w3d.labels import estimators, semantics
from w3d.schema import LabelClasses, Trajectory, grid_origin_for

_FUSION = {"past": None, "future": 0, "stride": 2, "carve": True}
_GT = {"backend": "gt"}
_EST = {"backend": "da3"}

PRESETS: dict[str, dict] = {
    # PERSIST as published: complete engine grid, engine semantics.
    "V0": {"geometry": "gt_grid", "semantics": "gt", "semantics_scope": "all"},
    # no 3D state: every voxel UNKNOWN, so the rasterised voxel conditioning carries no
    # information and the pixel denoiser is a pixel-history model with PERSIST's architecture
    # and training compute (RESEARCH.md: the `no3d` end of the retention scale)
    "no3d": {"geometry": "none", "semantics": "none"},
    # complete geometry, image-derived semantics
    "V1": {"geometry": "gt_grid", "semantics": "dino", "depth": _GT, "pose": "gt"},
    # visible surfaces only (GT depth + pose)
    "V2": {"geometry": "fused", "semantics": "dino", "depth": _GT, "pose": "gt"},
    # estimated depth, GT pose
    "V3": {"geometry": "fused", "semantics": "dino", "depth": _EST, "pose": "gt"},
    # fully estimated; the estimator's gauge (global Sim3) is removed against the GT path, since
    # a monocular trajectory has no gauge of its own and the grid is placed by the GT cameras.
    # Relative pose error and the estimator's scale drift are untouched.
    "V4": {
        "geometry": "fused",
        "semantics": "dino",
        "depth": _EST,
        "pose": "est",
        "pose_align": "sim3",
    },
    # fully estimated + non-causal fusion over the whole offline trajectory
    "V5": {
        "geometry": "fused",
        "semantics": "dino",
        "depth": _EST,
        "pose": "est",
        "pose_align": "sim3",
        "fusion": {"past": None, "future": None},
    },
}


def resolve(spec: dict | str) -> dict:
    """Expand a preset name or `{preset: Vk, ...overrides}` into a full spec."""
    if isinstance(spec, str):
        spec = {"preset": spec}
    spec = copy.deepcopy(spec)
    base = copy.deepcopy(PRESETS[spec.pop("preset")]) if "preset" in spec else {}
    for k, v in spec.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k].update(v)
        else:
            base[k] = v
    base["fusion"] = {**_FUSION, **base.get("fusion", {})}
    base.setdefault("depth", _GT)
    base.setdefault("pose", "gt")
    base.setdefault("semantics_scope", "observed")
    base.setdefault("cameras", "gt")
    if base["cameras"] not in ("gt", "est"):
        raise ValueError(f"cameras must be gt or est, got {base['cameras']!r}")
    if (
        base["pose"] == "est"
        and base["cameras"] == "gt"
        and base["depth"]["backend"] != "gt_noise"  # perturbs the GT poses in place: GT gauge
        and not (base.get("pose_align") == "sim3" or base.get("pose_backend"))
    ):
        # a raw estimator trajectory lives in its own gauge: fusing it into a grid placed by
        # the GT cameras would be nonsense, so gauge removal is mandatory here
        raise ValueError("pose=est with cameras=gt needs pose_align: sim3 (or a pose_backend)")
    if base["geometry"] == "none" and base["semantics"] != "none":
        raise ValueError("geometry=none has no voxels to label: use semantics=none")
    if base["semantics_scope"] == "all" and not (
        base["geometry"] == "gt_grid" and base["semantics"] == "gt"
    ):
        raise ValueError("semantics_scope=all requires geometry=gt_grid and semantics=gt")
    return base


def build(traj: Trajectory, spec: dict, featurizer=None, codebook=None):
    """Return (labels (T, X, Y, Z) int16, origin (T, 3), cameras dict, depthpose|None)."""
    spec = resolve(spec)
    T = traj.T
    fu = spec["fusion"]

    if spec["geometry"] == "none":
        # the no3d baseline: GT cameras and grid placement, nothing observed
        origin = (
            traj.gt_grid_origin
            if traj.gt_grid_origin is not None
            else grid_origin_for(
                -np.einsum("tji,tj->ti", traj.w2c[:, :3, :3], traj.w2c[:, :3, 3]),
                traj.voxel_size,
                traj.grid_dims,
            )
        )
        labels = np.full((T, *traj.grid_dims), LabelClasses.UNKNOWN, dtype=np.int16)
        return labels, origin, {"w2c": traj.w2c, "K": traj.K, "origin": origin}, None

    dp = None
    if spec["semantics_scope"] != "all":
        # rungs with GT pose also know the metric scale: estimators align to the camera path
        dp = estimators.estimate(traj, **spec["depth"], gt_pose=spec["pose"] == "gt")
        if spec.get("scale_align") == "oracle_depth":
            dp = estimators.oracle_depth_scale(dp, traj)
        if spec.get("depth_mask"):
            dp = estimators.mask_depth(dp, **spec["depth_mask"])
        if spec["pose"] == "est" and spec.get("pose_backend"):
            # poses from a second estimator (e.g. GT depth + DA3 poses isolates the pose axis)
            pdp = estimators.estimate(traj, **spec["pose_backend"], gt_pose=False)
            pdp = estimators.sim3_align_to_gt(pdp, traj)
            dp = estimators.DepthPose(dp.depth, dp.K, pdp.w2c, dp.conf)
        elif spec["pose"] == "est" and spec.get("pose_align") == "sim3":
            dp = estimators.sim3_align_to_gt(dp, traj)
        if spec.get("sky_mask"):
            dp = estimators.sky_mask(dp, traj, **spec["sky_mask"])

    if spec["pose"] == "est":
        assert dp is not None and dp.w2c is not None, "pose=est needs a backend that predicts pose"
        w2c, K = dp.w2c, dp.K
    else:
        w2c = traj.w2c
        K = dp.K if dp is not None else traj.K

    # grid placement and the exported camera conditioning follow `cameras`; fusion below always
    # uses the rung's own (possibly estimated) w2c/K, so on cameras=gt a pose error misplaces
    # voxels relative to the true cameras instead of moving the cameras with the voxels
    cond_w2c = traj.w2c if spec["cameras"] == "gt" else w2c
    centers = -np.einsum("tji,tj->ti", cond_w2c[:, :3, :3], cond_w2c[:, :3, 3])
    if spec["cameras"] == "gt" and traj.gt_grid_origin is not None:
        origin = traj.gt_grid_origin
    else:
        origin = grid_origin_for(centers, traj.voxel_size, traj.grid_dims)
    cameras = {"w2c": cond_w2c, "K": K, "origin": origin}

    if spec["semantics_scope"] == "all":
        assert traj.gt_grid is not None, f"{traj.env} has no GT grid; V0/V1 unavailable"
        return traj.gt_grid.copy(), origin, cameras, dp

    sem = semantics.pixel_semantics(
        traj, spec["semantics"], dp.depth.shape[1:], featurizer, codebook
    )

    def _observe(t: int) -> FrameObs:
        return observe_frame(
            dp.depth[t],
            K[t],
            w2c[t],
            None if sem is None else sem[t],
            traj.voxel_size,
            stride=fu["stride"],
            carve=fu["carve"],
        )

    # per-frame work is numpy-heavy and releases the GIL, so threads give a real speed-up
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as ex:
        obs: list[FrameObs] = list(ex.map(_observe, range(T)))
    labels = fuse_sequence(obs, origin, traj.grid_dims, fu["past"], fu["future"])

    if spec["geometry"] == "gt_grid":
        # complete GT occupancy; semantics from fused observations where seen
        assert traj.gt_grid is not None, f"{traj.env} has no GT grid; V1 unavailable"
        gt_occ = traj.gt_grid >= LabelClasses.OCC_UNLABELED
        seen_sem = labels >= LabelClasses.FIRST_SEMANTIC
        labels = np.where(
            gt_occ, np.where(seen_sem, labels, LabelClasses.OCC_UNLABELED), LabelClasses.FREE
        ).astype(np.int16)
    return labels, origin, cameras, dp


def num_classes(spec: dict, traj: Trajectory, codebook_k: int) -> int:
    spec = resolve(spec)
    if spec["semantics"] == "gt":
        return LabelClasses.num_classes(traj.num_gt_semantic)
    if spec["semantics"] == "dino":
        return LabelClasses.num_classes(codebook_k)
    return LabelClasses.num_classes(0)
