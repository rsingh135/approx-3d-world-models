"""Procedural voxel world with exact GT. CPU-only; used for tests and the smoke stage.

It exercises the whole pipeline (labels, label_eval, revisit detection, metrics) without a
simulator, so pipeline bugs are separated from environment/integration bugs.
"""

from __future__ import annotations

import numpy as np

from w3d.geometry import look_at_w2c
from w3d.schema import ActionSpec, LabelClasses, Trajectory, grid_origin_for

PALETTE = np.array(
    [[90, 160, 70], [120, 85, 50], [128, 128, 128], [60, 110, 40], [200, 190, 120]], np.uint8
)  # grass, dirt, stone, leaves, sand
NUM_SEM = len(PALETTE)


def make_world(seed: int, size: int = 48, height: int = 12) -> np.ndarray:
    """Dense world volume (X, Y, Z) int16: -1 = air, else semantic id in [0, NUM_SEM)."""
    rng = np.random.default_rng(seed)
    xs = np.arange(size)
    h = np.full((size, size), 3.0)
    for _ in range(4):
        fx, fy = rng.uniform(0.05, 0.25, 2)
        px, py = rng.uniform(0, 2 * np.pi, 2)
        h += rng.uniform(0.5, 1.5) * np.sin(fx * xs[:, None] + px) * np.cos(fy * xs[None, :] + py)
    h = np.clip(np.round(h), 1, height - 4).astype(int)
    vol = np.full((size, size, height), -1, np.int16)
    z = np.arange(height)[None, None, :]
    hz = h[..., None]
    vol[z < hz - 2] = 2
    vol[(z >= hz - 2) & (z < hz - 1)] = 1
    top = z == hz - 1
    vol[top & (hz > 2)] = 0  # grass
    vol[top & (hz <= 2)] = 4  # sand in low areas
    # trees: trunk (dirt) + leaves
    for _ in range(size // 6):
        x, y = rng.integers(3, size - 3, 2)
        ground = h[x, y]
        vol[x, y, ground : min(ground + 3, height)] = 1
        vol[x - 1 : x + 2, y - 1 : y + 2, min(ground + 3, height - 1)] = 3
    return vol


def raycast(
    vol: np.ndarray,
    K: np.ndarray,
    w2c: np.ndarray,
    H: int,
    W: int,
    voxel_size: float = 1.0,
    max_dist: float = 40.0,
    step: float | None = None,
    origin_idx=(0, 0, 0),
):
    """Depth (z) and semantic id per pixel of the first occupied voxel along each ray.

    `vol` is (X, Y, Z) int with -1 = empty; voxel (i,j,k) covers lattice index origin_idx+(i,j,k).
    Exact voxel traversal (Amanatides & Woo), vectorised over all rays: each ray is clipped to the
    grid's bounding box, then steps voxel by voxel, so cost is O(voxels crossed), not O(max_dist /
    step). `step` is accepted for backwards compatibility and ignored. Misses give depth 0, sem -1.
    Also used to render GT depth for environments whose GT is a voxel grid (Luanti).
    """
    dims = np.asarray(vol.shape, np.int64)
    origin_idx = np.asarray(origin_idx, np.float64)
    v, u = np.mgrid[0:H, 0:W]
    dirs_c = np.stack(
        [(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1
    ).reshape(-1, 3)
    c2w = np.linalg.inv(w2c)
    # grid coordinates: g = p_world / voxel_size - origin_idx = o + t * d, with t the z-depth
    o = c2w[:3, 3] / voxel_size - origin_idx
    d = (dirs_c @ c2w[:3, :3].T) / voxel_size
    n = len(d)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
        t_lo = (0.0 - o) * inv
        t_hi = (dims - o) * inv
    t_lo = np.where(np.isnan(t_lo), -np.inf, t_lo)
    t_hi = np.where(np.isnan(t_hi), np.inf, t_hi)
    # rays parallel to an axis and outside that slab never enter the box
    par = d == 0
    outside = par & ((o < 0) | (o >= dims))
    t_enter = np.maximum(np.minimum(t_lo, t_hi).max(1), 0.0)
    t_exit = np.minimum(np.maximum(t_lo, t_hi).min(1), max_dist)
    alive = (t_exit > t_enter) & ~outside.any(1)

    eps = 1e-6
    t = t_enter + eps
    pos = o + t[:, None] * d
    vox = np.clip(np.floor(pos).astype(np.int64), 0, dims - 1)
    sgn = np.sign(d).astype(np.int64)
    with np.errstate(divide="ignore"):
        t_delta = np.abs(inv)
    nxt = np.where(sgn > 0, vox + 1, vox).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_max = t[:, None] + (nxt - pos) * inv
    t_max = np.where(par, np.inf, t_max)

    depth = np.zeros(n, np.float32)
    sem = np.full(n, -1, np.int16)
    # Reported depth is the entry t plus 1e-3 voxel along the ray, so that unprojecting it and
    # flooring lands inside the hit voxel rather than on its entry face. At edges and corners the
    # traversal visits a voxel the ray only touches at a point; such a voxel is accepted as the
    # hit only if the nudged point actually floors into it, otherwise the ray keeps stepping.
    # This keeps GT depth and lattice fusion consistent by construction.
    nudge = 1e-3 / np.linalg.norm(d, axis=1)
    # The voxel the camera sits in is transparent: a camera inside an "occupied" node (water,
    # plants, ...) means that node does not block the view, and treating it as solid would
    # collapse the whole frame to depth ~0.
    cam_vox = np.floor(o).astype(np.int64)
    idx = np.flatnonzero(alive)
    while len(idx):
        vi = vox[idx]
        c = vol[vi[:, 0], vi[:, 1], vi[:, 2]]
        hit = (c >= 0) & ~(vi == cam_vox).all(1)
        if hit.any():
            th = t[idx] + nudge[idx]
            inside = (np.floor(o + th[:, None] * d[idx]).astype(np.int64) == vi).all(1)
            hit &= inside
        h = idx[hit]
        depth[h] = t[h] + nudge[h]
        sem[h] = c[hit]
        idx = idx[~hit]
        if not len(idx):
            break
        tm = t_max[idx]
        ax = tm.argmin(1)
        r = np.arange(len(idx))
        t[idx] = tm[r, ax]
        vox[idx, ax] += sgn[idx, ax]
        t_max[idx, ax] += t_delta[idx, ax]
        vi = vox[idx]
        keep = ((vi >= 0) & (vi < dims)).all(1) & (t[idx] < t_exit[idx])
        idx = idx[keep]
    return depth.reshape(H, W), sem.reshape(H, W)


def revisit_path(size: int, T: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Eye/target positions: go out along a curve, then come back the same way (revisits)."""
    half = T // 2
    s = np.linspace(0, 1, half)
    a0 = rng.uniform(0, 2 * np.pi)
    cx = size / 2 + (size * 0.3) * s * np.cos(a0 + 1.5 * s)
    cy = size / 2 + (size * 0.3) * s * np.sin(a0 + 1.5 * s)
    out = np.stack([cx, cy], -1)
    xy = np.concatenate([out, out[::-1]])[:T]
    heading = np.gradient(xy, axis=0)
    heading /= np.linalg.norm(heading, axis=-1, keepdims=True) + 1e-9
    return xy, heading


def generate(
    seed: int,
    T: int = 32,
    H: int = 48,
    W: int = 48,
    grid_dims=(24, 24, 12),
    eye_height: float = 10.0,
) -> Trajectory:
    rng = np.random.default_rng(seed)
    vol = make_world(seed)
    size = vol.shape[0]
    xy, heading = revisit_path(size, T, rng)
    f = 0.9 * W
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    w2cs, depths, sems = [], [], []
    for t in range(T):
        eye = np.array([xy[t, 0], xy[t, 1], eye_height])
        target = eye + np.array([heading[t, 0] * 4, heading[t, 1] * 4, -3.0])
        w2c = look_at_w2c(eye, target)
        d, s = raycast(vol, K, w2c, H, W)
        w2cs.append(w2c)
        depths.append(d)
        sems.append(s)
    depth = np.stack(depths)
    sem = np.stack(sems)
    rgb = np.where(sem[..., None] >= 0, PALETTE[np.clip(sem, 0, None)], np.array([150, 190, 240]))
    shade = np.clip(1.1 - depth / 60.0, 0.5, 1.0)[..., None]
    rgb = np.where(sem[..., None] >= 0, rgb * shade, rgb).astype(np.uint8)
    w2c = np.stack(w2cs)
    centers = -np.einsum("tji,tj->ti", w2c[:, :3, :3], w2c[:, :3, 3])
    origin = grid_origin_for(centers, 1.0, grid_dims)
    gt = np.stack([_crop(vol, o, grid_dims) for o in origin])

    # actions: movement bucket (stay/forward) x yaw bucket (none/left/right)
    yaw = np.unwrap(np.arctan2(heading[:, 1], heading[:, 0]))
    dyaw = np.diff(yaw, append=yaw[-1])
    move = (np.linalg.norm(np.diff(xy, axis=0, append=xy[-1:]), axis=-1) > 1e-3).astype(int)
    turn = np.where(dyaw > 0.02, 1, np.where(dyaw < -0.02, 2, 0))
    actions = np.stack([move, turn], -1).astype(np.int64)
    return Trajectory(
        env="synthetic",
        episode_id=f"syn{seed}",
        rgb=rgb,
        K=np.repeat(K[None], T, 0),
        w2c=w2c,
        actions=actions,
        action_spec=ActionSpec(["move", "turn"], [2, 3]),
        voxel_size=1.0,
        grid_dims=tuple(grid_dims),
        depth=depth,
        semantics=np.where(sem >= 0, LabelClasses.semantic(np.clip(sem, 0, None)), -1),
        gt_grid=gt,
        gt_grid_origin=origin,
        num_gt_semantic=NUM_SEM,
        meta={"seed": seed},
    )


def _crop(vol: np.ndarray, origin: np.ndarray, dims) -> np.ndarray:
    """Local GT grid in LabelClasses space; outside the world counts as FREE (air)."""
    out = np.full(tuple(dims), LabelClasses.FREE, np.int16)
    src_lo = np.maximum(origin, 0)
    src_hi = np.minimum(origin + np.asarray(dims), vol.shape)
    if (src_hi <= src_lo).any():
        return out
    dst_lo = src_lo - origin
    dst_hi = dst_lo + (src_hi - src_lo)
    block = vol[src_lo[0] : src_hi[0], src_lo[1] : src_hi[1], src_lo[2] : src_hi[2]]
    out[dst_lo[0] : dst_hi[0], dst_lo[1] : dst_hi[1], dst_lo[2] : dst_hi[2]] = np.where(
        block >= 0, LabelClasses.semantic(np.clip(block, 0, None)), LabelClasses.FREE
    )
    return out
