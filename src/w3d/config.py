"""experiment.yaml loading, validation and content-addressed cache keys.

orx runs every node from an immutable code snapshot with the same command, so all node-specific
choices live in experiment.yaml. Stage outputs are cached under $W3D_CACHE keyed by a hash of
exactly the config slice that determines them, so a child node reuses its parent's data, labels
and checkpoints whenever its change does not touch them.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import yaml

STAGES = ("smoke", "collect", "labels", "label_eval", "pixel_vae", "export", "train", "eval")
REQUIRED = ("name", "stage", "env", "seed")


def load(path: str | Path = "experiment.yaml") -> dict:
    cfg = _expand(yaml.safe_load(Path(path).read_text()))
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ValueError(f"experiment.yaml missing {missing}")
    stages = cfg["stage"] if isinstance(cfg["stage"], list) else [cfg["stage"]]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        raise ValueError(f"unknown stage(s) {bad}; valid: {STAGES}")
    cfg["stages"] = stages
    if cfg["env"] not in cfg.get("envs", {}):
        raise ValueError(f"env {cfg['env']!r} has no settings under envs:")
    cfg["env_cfg"] = cfg["envs"][cfg["env"]]
    cfg["_path"] = str(Path(path).resolve())
    return cfg


def _expand(obj):
    """Expand $VARS in string values (e.g. /scratch/gpfs/${USER})."""
    if isinstance(obj, dict):
        return {k: _expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand(v) for v in obj]
    return os.path.expandvars(obj) if isinstance(obj, str) else obj


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def cache_root() -> Path:
    root = Path(os.environ.get("W3D_CACHE", ".cache/w3d"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def split_env_cfg(cfg: dict, split: str) -> dict:
    """Env settings for one split. `eval.test_env` overrides keys for the test split only, so an
    eval-only node can roll out a model trained on older episodes over newly recorded test drives
    (e.g. carla collector_version 5) without changing its train/val keys or its weights."""
    over = cfg.get("eval", {}).get("test_env") if split == "test" else None
    return {**cfg["env_cfg"], **over} if over else cfg["env_cfg"]


def episodes_key(cfg: dict, split: str) -> dict:
    return {
        "env": cfg["env"],
        "env_cfg": split_env_cfg(cfg, split),
        "split": split,
        "n": cfg["data"][split],
        "seed": cfg["data"].get("seed", 0),
    }


def episodes_dir(cfg: dict, split: str) -> Path:
    k = episodes_key(cfg, split)
    return cache_root() / "episodes" / cfg["env"] / f"{split}-{digest(k)}"


def codebook_key(cfg: dict) -> dict:
    return {"episodes": episodes_key(cfg, "train"), "semantics": cfg.get("semantics", {})}


def labels_key(cfg: dict, split: str) -> dict:
    from w3d.labels.variants import resolve

    return {
        "episodes": episodes_key(cfg, split),
        "label": resolve(cfg["label"]),
        "codebook": codebook_key(cfg),
    }


def labels_dir(cfg: dict, split: str) -> Path:
    return cache_root() / "labels" / cfg["env"] / f"{split}-{digest(labels_key(cfg, split))}"


def export_dir(cfg: dict) -> Path:
    from w3d.persist_export import FORMAT

    return (
        cache_root()
        / "persist_datasets"
        / cfg["env"]
        / digest(
            {
                "train": labels_key(cfg, "train"),
                "val": labels_key(cfg, "val"),
                "export": cfg.get("export", {}),  # e.g. {video: v2} to force a re-export
                "format": FORMAT,
            }
        )
    )


def train_dir(cfg: dict) -> Path:
    key = {"data": export_dir(cfg).name, "train": cfg.get("train", {}), "seed": cfg["seed"]}
    return cache_root() / "runs" / cfg["env"] / digest(key)
