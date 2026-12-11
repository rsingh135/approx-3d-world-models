"""Real-video transfer evaluation (Phase D). No simulator; camera motion is the action.

Supported sources (`cfg.source`):
- `re10k`   : RealEstate10K camera files (one .txt per clip; line = timestamp fx fy cx cy 0 0
              followed by a row-major 3x4 w2c, intrinsics normalised) plus pre-extracted frames at
              `<frames_dir>/<clip>/<timestamp>.png`. Fetching frames from YouTube is a separate,
              manual step (licence/ToS); no GT depth or 3D.
- `posed_dir`: generic posed sequence `<root>/<seq>/{rgb/*.png, poses.npy (T,4,4) OpenCV c2w,
              K.npy (3,3), depth/*.png (uint16 mm, optional), mesh.ply (optional)}`. ScanNet++
              (licence-gated) is converted to this layout by its own script once access is granted.

Actions: relative camera motion discretised to multi-discrete
[forward (5 bins), lateral (5), yaw (5)].
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from w3d.envs.base import save_npz
from w3d.schema import ActionSpec, Trajectory

BINS = np.array([-np.inf, -0.6, -0.2, 0.2, 0.6, np.inf])


def pose_actions(c2w: np.ndarray, step_scale: float) -> np.ndarray:
    """Discretise per-step motion in the camera frame relative to `step_scale` (median step)."""
    rel = np.linalg.inv(c2w[:-1]) @ c2w[1:]
    fwd = rel[:, 2, 3] / step_scale
    lat = rel[:, 0, 3] / step_scale
    yaw = np.degrees(np.arctan2(rel[:, 0, 2], rel[:, 2, 2])) / 5.0
    a = np.stack([np.digitize(x, BINS[1:-1]) for x in (fwd, lat, yaw)], -1)
    return np.concatenate([a, a[-1:]], 0).astype(np.int64)


def _finish(env, ep, rgb, K, c2w, depth, cfg) -> Trajectory:
    steps = np.linalg.norm(np.diff(c2w[:, :3, 3], axis=0), axis=-1)
    scale = float(np.median(steps[steps > 0])) if (steps > 0).any() else 1.0
    vs = cfg.get("voxel_size", 0.1)
    dims = tuple(cfg.get("grid_dims", (48, 48, 32)))
    return Trajectory(
        env=env,
        episode_id=ep,
        rgb=rgb,
        K=K,
        w2c=np.linalg.inv(c2w),
        actions=pose_actions(c2w, scale),
        action_spec=ActionSpec(["fwd", "lat", "yaw"], [5, 5, 5]),
        voxel_size=vs,
        grid_dims=dims,
        depth=depth,
        meta={"source": cfg.get("source")},
    )


def load_re10k(txt: Path, frames_dir: Path, cfg: dict) -> Trajectory | None:
    import imageio.v3 as iio

    rows = [ln.split() for ln in txt.read_text().splitlines()[1:] if ln.strip()]
    ts = [r[0] for r in rows]
    paths = [frames_dir / txt.stem / f"{t}.png" for t in ts]
    if not all(p.exists() for p in paths):
        return None
    rgb = np.stack([iio.imread(p)[..., :3] for p in paths])
    H, W = rgb.shape[1:3]
    v = np.array([[float(x) for x in r[1:]] for r in rows])
    K = np.zeros((len(v), 3, 3))
    K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = (
        v[:, 0] * W,
        v[:, 1] * H,
        v[:, 2] * W,
        v[:, 3] * H,
        1,
    )
    w2c = np.tile(np.eye(4), (len(v), 1, 1))
    w2c[:, :3, :] = v[:, 6:18].reshape(-1, 3, 4)
    return _finish("realvideo", f"re10k_{txt.stem}", rgb, K, np.linalg.inv(w2c), None, cfg)


def load_posed_dir(seq: Path, cfg: dict) -> Trajectory:
    import imageio.v3 as iio

    rgb_paths = sorted((seq / "rgb").glob("*.png"))
    rgb = np.stack([iio.imread(p)[..., :3] for p in rgb_paths])
    c2w = np.load(seq / "poses.npy").astype(np.float64)
    K = np.tile(np.load(seq / "K.npy").astype(np.float64), (len(rgb), 1, 1))
    depth = None
    if (seq / "depth").exists():
        depth = np.stack(
            [
                iio.imread(p).astype(np.float32) / 1000.0
                for p in sorted((seq / "depth").glob("*.png"))
            ]
        )
    return _finish("realvideo", f"posed_{seq.name}", rgb, K, c2w, depth, cfg)


def collect(cfg: dict, out_dir: Path, split: str, n: int, seed: int) -> None:
    root = Path(cfg["root"]) / split
    if cfg["source"] == "re10k":
        items = sorted(root.glob("*.txt"))[:n]
        for txt in items:
            tr = load_re10k(txt, Path(cfg["frames_dir"]), cfg)
            if tr is not None:
                save_npz(tr, out_dir)
    elif cfg["source"] == "posed_dir":
        for seq in sorted(p for p in root.iterdir() if p.is_dir())[:n]:
            save_npz(load_posed_dir(seq, cfg), out_dir)
    else:
        raise ValueError(f"unknown realvideo source {cfg['source']!r}")
