"""Environment registry and the on-disk episode format shared by all adapters.

Every adapter exposes one function:
    collect(cfg, out_dir, split, n, seed) -> None   # generate/convert episodes (may need a sim)
Episodes are then read back with `iter_dir`, independent of the environment.

Episodes are stored as `<dir>/<episode_id>.npz` (see save/load_npz) so later stages never need
the simulator: only `collect` runs inside an environment container.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from w3d.schema import ActionSpec, Trajectory

ENVS = {
    "synthetic": "w3d.envs.synthetic_env",
    "luanti": "w3d.envs.luanti",
    "habitat": "w3d.envs.habitat",
    "carla": "w3d.envs.carla",
    "gta": "w3d.envs.gta",
    "realvideo": "w3d.envs.realvideo",
}

_ARRAYS = ("rgb", "K", "w2c", "actions", "depth", "semantics", "gt_grid", "gt_grid_origin")


def adapter(name: str):
    if name not in ENVS:
        raise ValueError(f"unknown env {name!r}; have {sorted(ENVS)}")
    return importlib.import_module(ENVS[name])


def save_npz(traj: Trajectory, out_dir: Path) -> Path:
    traj.validate()
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {k: getattr(traj, k) for k in _ARRAYS if getattr(traj, k) is not None}
    header = {
        "env": traj.env,
        "episode_id": traj.episode_id,
        "voxel_size": traj.voxel_size,
        "grid_dims": list(traj.grid_dims),
        "num_gt_semantic": traj.num_gt_semantic,
        "action_spec": {
            "names": traj.action_spec.names,
            "cardinalities": traj.action_spec.cardinalities,
        },
        "meta": traj.meta,
    }
    path = out_dir / f"{traj.episode_id}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, header=json.dumps(header), **arrays)
    tmp.rename(path)
    return path


def load_npz(path: Path) -> Trajectory:
    with np.load(path) as z:
        h = json.loads(str(z["header"]))
        arrays = {k: z[k] for k in _ARRAYS if k in z}
    return Trajectory(
        env=h["env"],
        episode_id=h["episode_id"],
        voxel_size=h["voxel_size"],
        grid_dims=tuple(h["grid_dims"]),
        num_gt_semantic=h["num_gt_semantic"],
        action_spec=ActionSpec(**h["action_spec"]),
        meta=h["meta"],
        **arrays,
    )


def iter_dir(d: Path, limit: int | None = None) -> Iterator[Trajectory]:
    paths = sorted(Path(d).glob("*.npz"))
    paths = [p for p in paths if not p.name.endswith(".tmp.npz")]
    for p in paths[:limit]:
        yield load_npz(p)
