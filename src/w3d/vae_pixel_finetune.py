"""Fine-tune PERSIST-team's pixel VAE: PERSIST's own trainer and loss, two changes.

- weights start from `--init-weights` (the published model.safetensors) instead of random;
  a resumed run (PERSIST's `resume: auto` over `--output-dir`) still overrides them with its
  checkpoint, because accelerate loads state after this hook runs.
- frames come from (N, H, W, 3) uint8 .npy arrays written by w3d.pixel_vae.extract_frames,
  not PERSIST's Minetest metadata layout.

Launched by w3d.pixel_vae.stage via `accelerate launch` with cwd = third_party/PERSIST.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

PERSIST_DIR = Path(
    os.environ.get("PERSIST_DIR", Path(__file__).resolve().parents[2] / "third_party/PERSIST")
)
sys.path.insert(0, str(PERSIST_DIR))
sys.path.insert(0, str(PERSIST_DIR / "train_scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import train_vae_pixel as T  # noqa: E402
import tyro  # noqa: E402
from loguru import logger  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402


class Frames(Dataset):
    """Random frames from a uint8 (N, H, W, 3) array, as [-1, 1] (3, H, W) tensors."""

    def __init__(self, path: str):
        self.path = path
        self.n = int(np.load(path, mmap_mode="r").shape[0])
        self.arr = None  # opened lazily per worker

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        if self.arr is None:
            self.arr = np.load(self.path, mmap_mode="r")
        img = torch.from_numpy(np.ascontiguousarray(self.arr[i])).permute(2, 0, 1).float()
        return {"image": img / 127.5 - 1.0}


@dataclass(kw_only=True)
class Args(T.TrainingArgs):
    init_weights: str
    """Published pixel VAE (model.safetensors) to start from"""
    train_frames: str
    val_frames: str
    dataset_path: str = "unused"
    learning_rate: float = 5e-05
    use_ema: bool = False  # the raw weights are what we keep; EMA at 0.9999 lags a short run


class Trainer(T.PixelVaeTrainer):
    def _loader(self, path: str, workers: int, prefetch: int) -> DataLoader:
        return DataLoader(
            Frames(path),
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=workers,
            persistent_workers=bool(workers),
            prefetch_factor=prefetch if workers else None,
            pin_memory=True,
            drop_last=True,
        )

    def prepare_dataset(self):
        c = self.cfg
        self.dataloader = self._loader(
            c.train_frames, c.dataloader_workers, c.dataloader_prefetch_factor
        )
        self.val_dataloader = self._loader(
            c.val_frames, c.val_dataloader_workers, c.val_dataloader_prefetch_factor
        )
        logger.info(
            f"frames: train {len(self.dataloader.dataset)}, val {len(self.val_dataloader.dataset)}"
        )

    def prepare_trainable_parameters(self):
        sd = {k.removeprefix("vae."): v for k, v in load_file(self.cfg.init_weights).items()}
        self.models["vae"].load_state_dict(sd)
        logger.info(f"pixel VAE initialised from {self.cfg.init_weights}")


def main(args: Args) -> None:
    from datetime import timedelta

    from accelerate import Accelerator
    from accelerate.utils import InitProcessGroupKwargs

    acc = Accelerator(
        mixed_precision=args.mixed_precision,
        project_dir=args.output_dir,
        kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(minutes=30))],
    )
    tr = Trainer(args, acc)
    tr.prepare_dataset()
    tr.prepare_models()
    tr.prepare_trainable_parameters()
    tr.prepare_optimizer()
    tr.prepare_accelerate()
    tr.train()


if __name__ == "__main__":
    main(tyro.cli(Args))
