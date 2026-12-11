"""Adapter wrapper for the procedural synthetic world (no simulator dependency)."""

from __future__ import annotations

from pathlib import Path

from w3d.envs import synthetic
from w3d.envs.base import save_npz

SPLIT_SEED_OFFSET = {"train": 0, "val": 100_000, "test": 200_000}


def collect(cfg: dict, out_dir: Path, split: str, n: int, seed: int) -> None:
    for i in range(n):
        s = SPLIT_SEED_OFFSET[split] + seed * 10_000 + i
        traj = synthetic.generate(
            s,
            T=cfg.get("episode_len", 32),
            H=cfg.get("height", 48),
            W=cfg.get("width", 48),
            grid_dims=tuple(cfg.get("grid_dims", (24, 24, 12))),
        )
        save_npz(traj, out_dir)
