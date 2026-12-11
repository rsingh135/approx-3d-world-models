"""Luanti (via PERSIST/Craftium) adapter.

Source data is PERSIST's dataset format (third_party/PERSIST/dataset_toolkits/data.md):
`<root>/{dataset_params.json, metadata.csv, mt_voxel_classdict.json, <local_path>/{data.npz, rgb.mp4}}`.

Conventions verified from PERSIST's code and `PERSIST-team/persist-eval-sample`:
- world axes ENU (z up); `extrinsics_global` = utils3d look-at = OpenCV w2c; intrinsics are
  normalised (uv in [0, 1]) -> multiply by (W, H).
- voxel k is centred at integer k (`compute_cam_pose_local` shifts by -0.5). We shift the world by
  +0.5 so that our lattice `floor(p)` matches. `obs_voxel_center` sits at grid index
  `voxel_info.origin_idx` (24 for the 48^3 grid).
- class ids come from `mt_voxel_classdict.json`; node ids in
  `active_voxel_preprocessing.empty_space_node_ids` (126, 127) are empty space.

GT depth/semantics are not stored by PERSIST; we render them from the GT local grid
(`synthetic.raycast`). The smoke/A0 stage checks the conventions end-to-end: V2 labels built
from this rendered depth must reproduce the GT grid's visible surfaces (occ precision ~1).
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from w3d.envs.base import save_npz
from w3d.envs.synthetic import raycast
from w3d.schema import ActionSpec, LabelClasses, Trajectory

PERSIST_DIR = Path(
    os.environ.get("PERSIST_DIR", Path(__file__).resolve().parents[3] / "third_party/PERSIST")
)


def collect(cfg: dict, out_dir: Path, split: str, n: int, seed: int) -> None:
    raw = Path(cfg["raw_dir"]) / split
    source = cfg.get("source", "craftium")
    if source == "hf_eval_sample":
        from huggingface_hub import snapshot_download

        raw = Path(
            snapshot_download(repo_id="PERSIST-team/persist-eval-sample", repo_type="dataset")
        )
    elif source == "craftium":
        _generate_craftium(cfg, raw, split, n, seed)
    elif source != "existing":
        raise ValueError(f"unknown luanti source {source!r}")
    rows = _valid_rows(raw)
    if source != "craftium":
        # one pre-recorded pool serves every split: carve disjoint shuffled pools so train/val/test
        # never share a level
        rows = _split_pool(rows, split, cfg.get("split_fractions", (0.8, 0.1, 0.1)), seed)
    if len(rows) < n:
        raise ValueError(f"luanti/{split}: asked for {n} episodes, pool has {len(rows)}")
    convert(raw, out_dir, cfg, rows[:n])


def _split_pool(rows: list[dict], split: str, fractions, seed: int) -> list[dict]:
    order = ("train", "val", "test")
    assert split in order, split
    f = np.asarray(fractions, float)
    f = f / f.sum()
    perm = np.random.default_rng(seed).permutation(len(rows))
    edges = np.round(np.cumsum(np.concatenate([[0.0], f])) * len(rows)).astype(int)
    i = order.index(split)
    return [rows[j] for j in perm[edges[i] : edges[i + 1]]]


def _generate_craftium(cfg: dict, raw: Path, split: str, n: int, seed: int) -> None:
    """Run PERSIST's Craftium data generator in parallel worker processes, then build metadata."""
    name = raw.name
    common = [
        "python",
        "dataset_toolkits/generate_raw_data.py",
        "--dataset_dir",
        str(raw.parent),
        "--dataset_name",
        name,
        "--env_id",
        cfg.get("env_id", "OpenWorldCreative-v0"),
        "--ep_timesteps",
        str(cfg.get("episode_len", 400)),
    ]
    if not (raw / "dataset_params.json").exists():
        subprocess.run([*common, "--init", "--num_levels", str(n)], cwd=PERSIST_DIR, check=True)
    world = int(cfg.get("workers", os.cpu_count() or 1))
    procs = [
        subprocess.Popen(
            [*common, "--disable_commit_check", "--world-size", str(world), "--rank", str(r)],
            cwd=PERSIST_DIR,
        )
        for r in range(world)
    ]
    if any(p.wait() for p in procs):
        raise RuntimeError("craftium data generation failed on at least one rank")
    subprocess.run(
        [
            "bash",
            "dataset_toolkits/build_dataset.sh",
            str(raw),
            "--default-classdict",
            "dataset_toolkits/default_mt_voxel_classdict.json",
        ],
        cwd=PERSIST_DIR,
        check=True,
    )


def convert(raw: Path, out_dir: Path, cfg: dict, rows: list[dict]) -> None:
    jobs = [(raw, r["local_path"], r["sha256"], out_dir, cfg) for r in rows]
    workers = int(cfg.get("workers", os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=min(workers, max(1, len(jobs)))) as ex:
        for _ in ex.map(_convert_one, jobs):
            pass


def _valid_rows(raw: Path) -> list[dict]:
    with open(raw / "metadata.csv") as f:
        rows = list(csv.DictReader(f))
    return [
        r
        for r in rows
        if r.get("preprocessed", "True") == "True" and float(r.get("level_quality_score") or 0) > 0
    ]


def _convert_one(job) -> None:
    raw, local_path, sha, out_dir, cfg = job
    if (out_dir / f"{sha}.npz").exists():
        return
    save_npz(load_level(raw, local_path, sha, cfg), out_dir)


def class_lut(raw: Path) -> tuple[np.ndarray, int]:
    """Lookup (node_id, node_param) -> LabelClasses id, and number of semantic classes."""
    params = json.loads((raw / "dataset_params.json").read_text())
    empty = set(params["voxel_info"]["active_voxel_preprocessing"]["empty_space_node_ids"])
    cd = json.loads((raw / "mt_voxel_classdict.json").read_text())["node_classes"]
    pairs = [(int(k), tuple(v)) for k, v in cd.items()]
    max_node = max(p[1][0] for p in pairs)
    max_param = max(p[1][1] for p in pairs)
    lut = np.full((max_node + 1, max_param + 1), LabelClasses.UNKNOWN, np.int16)
    sem_ids = sorted(k for k, (node, _) in pairs if node not in empty)
    remap = {k: i for i, k in enumerate(sem_ids)}
    for k, (node, param) in pairs:
        lut[node, param] = (
            LabelClasses.FREE if node in empty else LabelClasses.FIRST_SEMANTIC + remap[k]
        )
    for node in empty:  # any param of an empty-space node is empty
        if node <= max_node:
            lut[node, :] = LabelClasses.FREE
    return lut, len(sem_ids)


def load_level(raw: Path, local_path: str, sha: str, cfg: dict) -> Trajectory:
    import imageio.v3 as iio

    params = json.loads((raw / "dataset_params.json").read_text())
    vi = params["voxel_info"]
    dims = tuple(vi["dims"][:3])
    origin_idx = np.asarray(vi["origin_idx"])
    lut, n_sem = class_lut(raw)

    d = np.load(raw / local_path / "data.npz", allow_pickle=False)
    rgb = iio.imread(raw / local_path / "rgb.mp4", plugin="pyav")
    T = min(len(rgb), len(d["action"]), int(cfg.get("max_frames") or 10**9))
    rgb = rgb[:T]
    H, W = rgb.shape[1:3]

    # world shift +0.5 so lattice floor() matches Minetest's voxel-centred integer coords
    shift = np.eye(4)
    shift[:3, 3] = -0.5
    w2c = d["extrinsics_global"][:T].astype(np.float64) @ shift
    K = d["intrinsics"][:T].astype(np.float64).copy()
    K[:, 0] *= W
    K[:, 1] *= H

    mt = d["obs_voxel_mt"][:T, : dims[0], : dims[1], : dims[2]]  # right crop to dims
    node = np.clip(mt[..., 0], 0, lut.shape[0] - 1)
    par = np.clip(mt[..., 1], 0, lut.shape[1] - 1)
    gt = lut[node, par]
    gt[(mt[..., 0] >= lut.shape[0]) | (mt[..., 1] >= lut.shape[1])] = LabelClasses.UNKNOWN
    origin = np.round(d["obs_voxel_center"][:T]).astype(np.int64) - origin_idx

    depth = np.zeros((T, H, W), np.float32)
    sem = np.full((T, H, W), -1, np.int16)
    if cfg.get("render_gt_depth", True):
        for t in range(T):
            vol = np.where(gt[t] >= LabelClasses.OCC_UNLABELED, gt[t], -1)
            depth[t], sem[t] = raycast(
                vol,
                K[t],
                w2c[t],
                H,
                W,
                origin_idx=origin[t],
                max_dist=float(np.linalg.norm(dims)),
                step=cfg.get("ray_step", 0.1),
            )

    # Craftium actions are multi-binary key/mouse flags, (T, 23) bool in the released data
    raw_actions = d["action"][:T]
    actions = raw_actions.astype(np.int64).reshape(T, -1)
    card = 2 if raw_actions.dtype == bool else int(cfg.get("num_actions", actions.max() + 1))
    return Trajectory(
        env="luanti",
        episode_id=sha,
        rgb=rgb,
        K=K,
        w2c=w2c,
        actions=actions,
        action_spec=ActionSpec(
            [f"a{i}" for i in range(actions.shape[1])], [card] * actions.shape[1]
        ),
        voxel_size=1.0,
        grid_dims=dims,
        depth=depth,
        semantics=sem,
        gt_grid=gt.astype(np.int16),
        gt_grid_origin=origin,
        num_gt_semantic=n_sem,
        meta={"local_path": local_path, "persist_root": str(raw)},
    )
