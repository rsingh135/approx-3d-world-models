"""The pixel VAE: PERSIST-team's published weights, or a fine-tune of them on this env's frames.

The pixel VAE never sees 3D labels, so it is shared by every label rung of an env: its cache key
is the train/val episodes plus the fine-tune spec, not the labels. Luanti uses the published
weights as they are (`train.components.vae_pixel: {pretrained: true}`). Other domains reconstruct
far worse through them (CARLA 24-27 dB vs Luanti 36 dB PSNR, carla-fit-probe), which caps every
pixel metric before the world model is involved, so they fine-tune first:

    train.components.vae_pixel: {finetune: true, args: [--total-steps, 10000, --batch-size, 8]}

`args` go to PERSIST's train_vae_pixel.py CLI (learning rate, KL weight, ...). The stage writes
the fine-tuned weights to `<cache>/pixel_vae/<env>/<key>/model.safetensors` and records the
reconstruction PSNR / SSIM / LPIPS on the test split before and after.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from w3d import config as C
from w3d import persist_train as PT
from w3d.envs.base import iter_dir
from w3d.summary import Summary

PERSIST_DIR = Path(
    os.environ.get("PERSIST_DIR", Path(__file__).resolve().parents[2] / "third_party/PERSIST")
)
VERSION = 1  # bump when the fine-tune recipe changes in code (not via args)
FRAME_STRIDE = 2  # consecutive frames at 10 Hz are near-duplicates; every 2nd keeps the data small


def spec(cfg: dict) -> dict:
    return cfg.get("train", {}).get("components", {}).get("vae_pixel") or {"pretrained": True}


def finetuned(cfg: dict) -> bool:
    return bool(spec(cfg).get("finetune"))


def vae_seed(cfg: dict) -> int:
    """Seed of the pixel VAE fine-tune: `vae_pixel.seed` if set, else the run seed. Setting it lets a
    seed-1 world model reuse the seed-0 fine-tuned VAE, so a seed replicate varies the world model's
    training only and keeps the same frame encoder as the seed-0 runs it is compared with."""
    return spec(cfg).get("seed", cfg["seed"])


def published_path() -> Path:
    """PERSIST-team's pixel VAE from the HF cache (prefetched by setup; compute nodes are offline)."""
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            "PERSIST-team/persist-pixel-vae", "model.safetensors", local_files_only=True
        )
    )


def out_dir(cfg: dict) -> Path:
    key = {
        "train": C.episodes_key(cfg, "train"),
        "val": C.episodes_key(cfg, "val"),
        "spec": {k: v for k, v in spec(cfg).items() if k != "seed"},  # seed is keyed below
        "seed": vae_seed(cfg),
        "version": VERSION,
    }
    return C.cache_root() / "pixel_vae" / cfg["env"] / C.digest(key)


def weights(cfg: dict) -> Path:
    """The pixel VAE every later stage (latent encoding, eval) must use for this config."""
    if not finetuned(cfg):
        return published_path()
    w = out_dir(cfg) / "model.safetensors"
    if not w.exists():
        raise FileNotFoundError(f"{w} missing: run the pixel_vae stage first")
    return w


def model_args(cfg: dict, pipeline_dir: Path):
    """ViTVaeArgs of the pipeline, sized to this env's frames."""
    from w3d.stages import _data_shape

    return PT.configured(PT.load_model_configs(pipeline_dir), "ViTVaeArgs", _data_shape(cfg))


# --------------------------------------------------------------------------- frames
def extract_frames(episodes: Path, out: Path, stride: int = FRAME_STRIDE) -> Path:
    """Every `stride`-th RGB frame of every episode in one (N, H, W, 3) uint8 .npy (memmapped by
    the trainer's loader; the episode .npz files hold depth and grids too and are slow to open)."""
    if out.exists():
        return out
    trajs = sorted(Path(episodes).glob("*.npz"))
    trajs = [p for p in trajs if not p.name.endswith(".tmp.npz")]
    n, hw = 0, None
    for tr in iter_dir(episodes):  # pass 1: count (headers only would need a format change)
        n += len(tr.rgb[::stride])
        hw = tr.rgb.shape[1:3]
    assert n and len(trajs), f"no episodes in {episodes}"
    tmp = out.with_suffix(".tmp.npy")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(n, *hw, 3))
    i = 0
    for tr in iter_dir(episodes):
        f = tr.rgb[::stride]
        mm[i : i + len(f)] = f
        i += len(f)
    mm.flush()
    del mm
    tmp.rename(out)
    return out


def sample_frames(episodes: Path, n: int, seed: int = 0) -> np.ndarray:
    """`n` frames spread evenly over the episodes of a dir, (n, H, W, 3) uint8."""
    rng = np.random.default_rng(seed)
    trajs = list(iter_dir(episodes))
    per = max(1, -(-n // len(trajs)))
    out = []
    for tr in trajs:
        idx = rng.choice(len(tr.rgb), size=min(per, len(tr.rgb)), replace=False)
        out.append(tr.rgb[np.sort(idx)])
    return np.concatenate(out)[:n]


# --------------------------------------------------------------------------- scoring
def load(path: Path, args=None):
    sys.path.insert(0, str(PERSIST_DIR))
    import dataclasses

    from dataset_toolkits.encode_pixel_latents import load_pixel_vae_model
    from models import vae_pixel

    # the pipeline's ViTVaeArgs copy may lack the model-class `name`; rebuild PERSIST's own
    a = vae_pixel.ViTVaeArgs() if args is None else vae_pixel.ViTVaeArgs(**dataclasses.asdict(args))
    return load_pixel_vae_model(str(path), a)


def recon_scores(vae, frames: np.ndarray, lp, hw: tuple[int, int] | None = None) -> dict:
    """PSNR / SSIM / LPIPS of encode -> posterior mode -> decode (the latents PERSIST trains on)."""
    import torch
    import torch.nn.functional as F

    from w3d.eval.metrics import psnr as psnr_u8
    from w3d.eval.metrics import ssim

    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    if hw is not None and tuple(x.shape[-2:]) != tuple(hw):
        x = F.interpolate(x, size=hw, mode="bilinear", antialias=True, align_corners=False)
    to_u8 = lambda t: (t.permute(0, 2, 3, 1) * 255).round().byte().cpu().numpy()  # noqa: E731
    ps, ss, lps = [], [], []
    with torch.no_grad():
        for b in x.split(8):
            b = b.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = vae.decode(vae.encode(b * 2 - 1).mode())
            y = (y.float().clamp(-1, 1) + 1) / 2
            yu, bu = to_u8(y), to_u8(b)
            ps += [psnr_u8(yu[i], bu[i]) for i in range(len(b))]
            ss += [ssim(yu[i], bu[i]) for i in range(len(b))]
            lps += lp(y * 2 - 1, b * 2 - 1).flatten().tolist()
    return {
        "psnr": float(np.mean(ps)),
        "ssim": float(np.mean(ss)),
        "lpips": float(np.mean(lps)),
        "n": len(ps),
    }


def _score(path: Path, args, frames: np.ndarray, hw) -> dict:
    import lpips
    import torch

    lp = lpips.LPIPS(net="alex", verbose=False).cuda()
    vae = load(path, args)
    out = recon_scores(vae, frames, lp, hw)
    del vae, lp
    torch.cuda.empty_cache()
    return out


# --------------------------------------------------------------------------- stage
def stage(cfg: dict, S: Summary, pipeline_dir: Path, gpus: int) -> None:
    """Fine-tune the published pixel VAE on this env's train frames (no-op when not configured)."""
    if not finetuned(cfg):
        return
    out = out_dir(cfg)
    final = out / "model.safetensors"
    margs = model_args(cfg, pipeline_dir)
    hw = (margs.input_height, margs.input_width)
    eval_split = "test" if cfg["data"].get("test") else "val"
    frames = sample_frames(C.episodes_dir(cfg, eval_split), 96, seed=vae_seed(cfg))
    if not final.exists():
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        train_np = extract_frames(C.episodes_dir(cfg, "train"), out / "frames_train.npy")
        val_np = extract_frames(C.episodes_dir(cfg, "val"), out / "frames_val.npy")
        args = [
            "--run-name",
            "vae_pixel_ft",
            "--output-dir",
            out / "trainer",
            "--random-seed",
            vae_seed(cfg),
            "--init-weights",
            published_path(),
            "--train-frames",
            train_np,
            "--val-frames",
            val_np,
            *PT.tyro_flags("model", margs),
            *PT.with_final_save(spec(cfg).get("args", [])),
        ]
        cmd = ["accelerate", "launch", "--mixed_precision", "bf16", "--num_processes", str(gpus)]
        if gpus > 1:
            cmd.append("--multi_gpu")
        cmd += [str(Path(__file__).with_name("vae_pixel_finetune.py")), *map(str, args)]
        print("[w3d] " + " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=PERSIST_DIR, check=True)
        ckpt = PT.latest_checkpoint(out / "trainer")
        shutil.copy(ckpt / "model.safetensors", final.with_suffix(".tmp"))
        final.with_suffix(".tmp").rename(final)
        S.metric("pixel_vae", {"finetune_sec": round(time.time() - t0, 1), "checkpoint": str(ckpt)})
    before = _score(published_path(), margs, frames, hw)
    after = _score(final, margs, frames, hw)
    S.metric("pixel_vae", {f"{eval_split}_published_{k}": v for k, v in before.items()})
    S.metric("pixel_vae", {f"{eval_split}_finetuned_{k}": v for k, v in after.items()})
    S.artifact("pixel_vae", final)
