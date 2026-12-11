"""Glue between our export and PERSIST's training / inference CLIs.

The architecture is read from a PERSIST pipeline folder (`pipeline.json` + `model_configs.py`,
the published S variant by default). Every model dataclass there becomes tyro flags for the
matching trainer, with the dataset-dependent fields (class vocabulary, grid side, action width,
frame size) overridden from our export. The same folder, rewritten with those values and with our
latent statistics, is what `run_inference` loads at eval time, so training and rollout can never
disagree on the architecture. Nothing here imports torch; it is plain CLI assembly.
"""

from __future__ import annotations

import csv
import dataclasses
import importlib.util
import json
import re
from pathlib import Path

import numpy as np

MODEL_KEYS = (
    "voxel_encoder",
    "voxel_decoder",
    "pixel_vae",
    "camera_model",
    "voxel_denoiser",
    "pixel_denoiser",
    "voxel_class_embedder",
)
# PERSIST trains its denoisers with diffusion forcing; these sampler fields are shared between the
# training schedule (trainers/flow_euler.py) and pipeline.json's inference samplers
DIFFUSION_KEYS = (
    "sigma_min",
    "noise_cond",
    "noise_abs_max",
    "rescale_t_inference",
    "min_noise_level_inference",
)
PIXEL_PATCH = 10  # ViTVae patch size: pixel latents are (H/10, W/10)
VOXEL_DOWN = 4  # ResNet3d VAE with three channel stages halves the grid twice


@dataclasses.dataclass(frozen=True)
class DataShape:
    """What the export fixes about the architecture."""

    num_classes: int
    grid: int  # voxel grid side (cubic)
    action_dim: int  # width of the exported action bit vector
    frame_hw: tuple[int, int]

    @property
    def latent_hw(self) -> tuple[int, int]:
        h, w = self.frame_hw
        assert h % PIXEL_PATCH == 0 and w % PIXEL_PATCH == 0, f"frame {h}x{w} not /{PIXEL_PATCH}"
        return h // PIXEL_PATCH, w // PIXEL_PATCH

    @property
    def latent_grid(self) -> int:
        assert self.grid % VOXEL_DOWN == 0, f"grid side {self.grid} not divisible by {VOXEL_DOWN}"
        return self.grid // VOXEL_DOWN


def overrides(shape: DataShape, mod) -> dict[str, dict]:
    """Per model-config class: the fields our data decides. Everything else stays as published."""
    N, R, A = shape.num_classes, shape.grid, shape.action_dim
    H, W = shape.frame_hw
    h, w = shape.latent_hw
    r = shape.latent_grid
    raster_c = mod.FrameDepthStackPixelDitDenoiserArgs().raster_cond_shape[0]
    pixel_c = mod.VoxelDitDenoiserArgs().pixel_cond_shape[0]
    return {
        "ResNetEncoderArgs": {"in_channels": N, "input_x": R, "input_y": R, "input_z": R},
        "ResNetDecoderArgs": {"out_channels": N},
        "ViTVaeArgs": {"input_height": H, "input_width": W},
        "CameraTransformerArgs": {"action_cond_dim": A, "voxel_vocab_size": N},
        "VoxelDitDenoiserArgs": {
            "input_x": r,
            "input_y": r,
            "input_z": r,
            "action_cond_dim": A,
            "pixel_cond_shape": (pixel_c, h, w),
        },
        "FrameDepthStackPixelDitDenoiserArgs": {
            "input_h": h,
            "input_w": w,
            "raster_cond_shape": (raster_c, h, w),
            "action_cond_dim": A,
        },
        "VoxelClassEmbedderArgs": {"num_embeddings": N},
    }


def load_model_configs(pipeline_dir: Path):
    spec = importlib.util.spec_from_file_location(
        f"w3d_model_configs_{abs(hash(str(pipeline_dir)))}", Path(pipeline_dir) / "model_configs.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def configured(mod, cls_name: str, shape: DataShape):
    cfg = getattr(mod, cls_name)()
    for k, v in overrides(shape, mod).get(cls_name, {}).items():
        setattr(cfg, k, v)
    return cfg


def _dash(name: str) -> str:
    return name.replace("_", "-")


def tyro_flags(prefix: str, obj) -> list[str]:
    """Every field of a (nested) dataclass as `--prefix.field value` tyro flags."""
    out: list[str] = []
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name)
        flag = f"{prefix}.{_dash(f.name)}"
        if dataclasses.is_dataclass(v):
            out += tyro_flags(flag, v)
        elif v is None:
            continue
        elif isinstance(v, bool):
            out.append(f"--{flag}" if v else f"--{prefix}.no-{_dash(f.name)}")
        elif isinstance(v, (tuple, list)):
            out += [f"--{flag}", *map(str, v)]
        elif isinstance(v, float) and f.type is int and v.is_integer():
            out += [f"--{flag}", str(int(v))]  # e.g. `mlp_ratio: int = 4.0` in model_configs.py
        else:
            out += [f"--{flag}", str(v)]
    return out


def diffusion_flags(pipeline_dir: Path, which: str) -> list[str]:
    """The `diffusion:` subcommand for a denoiser trainer, with the schedule the pipeline samples."""
    args = json.loads((Path(pipeline_dir) / "pipeline.json").read_text())["args"]
    sampler = args[f"{which}_sampler"]["args"]
    out = ["diffusion:diffusion-forcing"]
    for k in DIFFUSION_KEYS:
        if k in sampler:
            out += [f"--diffusion.{_dash(k)}", str(sampler[k])]
    return out


def with_final_save(user_args: list) -> list[str]:
    """PERSIST only checkpoints every `i_save` steps (no save at the end): make the last step one."""
    args = [str(a) for a in user_args]
    if "--total-steps" in args and "--i-save" not in args:
        args += ["--i-save", args[args.index("--total-steps") + 1]]
    return args


LATENT_TRAINERS = ("diffuser_voxel", "camera", "diffuser_pixel")


def validation_guard(data: Path, args: list[str]) -> list[str]:
    """Disable PERSIST's periodic validation when the split cannot fill one batch.

    Every trainer pulls one batch every `i_val` steps from `infinite_loader(val_dataloader)`;
    with `drop_last=True` a validation split smaller than the batch yields no batches and
    `next()` spins forever (train-smoke 2026-10-10: 3.5 h at step 50, 100 % CPU, no error).
    The count is instances (rows flagged `validation_set`), which is exact for the voxel VAE
    and conservative for the frame-window datasets of the other trainers.
    """
    meta = data / "metadata.csv"
    if "--i-val" in args or "--batch-size" not in args or not meta.exists():
        return args
    with open(meta, newline="") as f:
        n_val = sum(r["validation_set"] == "True" for r in csv.DictReader(f))
    if n_val < int(args[args.index("--batch-size") + 1]):
        return args + ["--i-val", "0"]
    return args


def component_args(
    comp: str,
    shape: DataShape,
    pipeline_dir: Path,
    user_args: list,
    *,
    data: Path,
    out_dir: Path,
    seed: int,
    voxel_decoder_ckpt: Path | None = None,
) -> list[str]:
    """Full argv (after the script path) for one PERSIST trainer."""
    mod = load_model_configs(pipeline_dir)
    base = [
        "--run-name",
        comp,
        "--dataset-path",
        str(data),
        "--output-dir",
        str(out_dir),
        "--random-seed",
        str(seed),
    ]
    sub: list[str] = []
    if comp == "vae_voxel":
        arch = tyro_flags("encoder", configured(mod, "ResNetEncoderArgs", shape)) + tyro_flags(
            "decoder", configured(mod, "ResNetDecoderArgs", shape)
        )
    elif comp == "diffuser_voxel":
        arch = tyro_flags("denoiser", configured(mod, "VoxelDitDenoiserArgs", shape))
        sub = diffusion_flags(pipeline_dir, "voxel")
    elif comp == "camera":
        arch = tyro_flags("model", configured(mod, "CameraTransformerArgs", shape))
    elif comp == "diffuser_pixel":
        assert voxel_decoder_ckpt is not None, "pixel denoiser needs the trained voxel decoder"
        arch = (
            tyro_flags("denoiser", configured(mod, "FrameDepthStackPixelDitDenoiserArgs", shape))
            + tyro_flags("voxel-decoder", configured(mod, "ResNetDecoderArgs", shape))
            + [
                "--voxel-decoder-checkpoint",
                str(voxel_decoder_ckpt),
                "--voxel-embedding-dim",
                str(mod.VoxelClassEmbedderArgs().embedding_dim),
            ]
        )
        sub = diffusion_flags(pipeline_dir, "pixel")
    else:
        raise ValueError(f"no trainer for component {comp!r}")
    args = validation_guard(data, with_final_save(user_args))
    if comp in LATENT_TRAINERS and "--remove-bad-frames" not in args:
        # PERSIST's latent trainers default to heuristics that drop Minetest recording artefacts
        # (unstable fps, camera jumps, aliased partial voxel updates); the last one needs the
        # `importance_masks` that only `dataset_toolkits/process_mt_data.py` writes, so with our
        # export the dataset resamples forever and dies with RecursionError. Our episodes are
        # rendered per frame at a fixed dt with exact poses and labels, so nothing to filter.
        args = args + ["--no-remove-bad-frames"]
    # tyro: the subcommand must follow every flag of the parent config
    return base + arch + args + sub


def voxel_encoder_args(shape: DataShape, pipeline_dir: Path) -> list[str]:
    """Flags for dataset_toolkits/encode_voxel_latents.py matching the trained encoder."""
    enc = configured(load_model_configs(pipeline_dir), "ResNetEncoderArgs", shape)
    return [
        "--input_resolution",
        str(enc.input_x),
        "--in_channels",
        str(enc.in_channels),
        "--latent_channels",
        str(enc.latent_channels),
        "--channels",
        ",".join(map(str, enc.channels)),
        "--num_res_blocks",
        str(enc.num_res_blocks),
    ]


def pixel_encoder_args(shape: DataShape, pipeline_dir: Path) -> list[str]:
    """Flags for dataset_toolkits/encode_pixel_latents.py matching the (pretrained) pixel VAE."""
    vae = configured(load_model_configs(pipeline_dir), "ViTVaeArgs", shape)
    return tyro_flags("model", vae) + ["--patch-size", str(vae.patch_size)]


def latest_checkpoint(component_dir: Path, step: int | None = None) -> Path:
    """`<run>/checkpoints/checkpoint_<step>` under a component's output dir.

    The largest step by default; `step` selects an earlier one kept by `--i-save` (the
    convergence check in `eval.checkpoint_steps`).
    """
    cands = [
        p
        for p in Path(component_dir).glob("*/checkpoints/checkpoint_*")
        if p.name.split("_")[-1].isdigit() and (p / "model.safetensors").exists()
    ]
    assert cands, f"no checkpoint with model.safetensors under {component_dir}"
    if step is not None:
        hits = [p for p in cands if int(p.name.split("_")[-1]) == step]
        assert hits, f"no checkpoint_{step} under {component_dir}"
        return hits[0]
    return max(cands, key=lambda p: int(p.name.split("_")[-1]))


def drop_optimizer_state(ckpt: Path) -> list[str]:
    """Remove accelerate's optimizer state from a finished component's checkpoint.

    `optimizer.bin` is two fp32 copies of the parameters (Adam moments): 1.1 GB for the voxel
    VAE, ~5.5 GB for the 687M-parameter voxel denoiser, and scratch on Adroit is capped at
    93 GiB (train-smoke attempt 4 died on `Disk quota exceeded`). Only a finished component is
    pruned, so `--resume auto` still works for a component that is still training.
    """
    removed = []
    for f in Path(ckpt).glob("optimizer*.bin"):
        f.unlink()
        removed.append(f.name)
    return removed


def valid_safetensors(path: Path) -> bool:
    """Header check without torch: 8-byte length, a JSON dict, data offsets inside the file."""
    try:
        size = Path(path).stat().st_size
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if n == 0 or 8 + n > size:
                return False
            header = json.loads(f.read(n))
        end = size - 8 - n
        return isinstance(header, dict) and all(
            v["data_offsets"][1] <= end for k, v in header.items() if k != "__metadata__"
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


LATENT_KINDS = ("pixel", "voxel")


def missing_latents(data: Path) -> dict[str, list[str]]:
    """Levels in metadata.csv without a latent file, per kind.

    encode_pixel_latents.py logs a decode error and skips the level instead of failing, so a
    partial encode only surfaces later as the diffusers sampling from a near-empty dataset
    (``num_samples=0`` for the validation split). Checked right after the encoders run.
    """
    data = Path(data)
    with open(data / "metadata.csv", newline="") as f:
        shas = [row["sha256"] for row in csv.DictReader(f)]
    out = {}
    for kind in LATENT_KINDS:
        d = data / f"{kind}_latents"
        gone = [s for s in shas if not (d / f"{s}.safetensors").exists()]
        if gone:
            out[kind] = gone
    return out


def prune_corrupt_latents(data: Path) -> dict[str, list[str]]:
    """Drop unreadable latent files and un-mark them in metadata.csv so the encoders redo them.

    A write that dies half-way (train-smoke attempt 4, `Disk quota exceeded`) can leave a
    full-size file of zeros. build_metadata then records the level as generated, the encoders
    skip it, and every trainer that samples it fails until PERSIST's resampling loop hits
    RecursionError (attempt 5). Returns the pruned shas per kind.
    """
    data = Path(data)
    meta = data / "metadata.csv"
    if not meta.exists():
        return {}
    with open(meta, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = reader.fieldnames or []
    pruned: dict[str, list[str]] = {}
    for kind in LATENT_KINDS:
        col = f"{kind}_latent_generated"
        if col not in fields:
            continue
        for r in rows:
            if r[col] != "True":
                continue
            p = data / f"{kind}_latents" / f"{r['sha256']}.safetensors"
            if not valid_safetensors(p):
                p.unlink(missing_ok=True)
                r[col] = "False"
                pruned.setdefault(kind, []).append(r["sha256"])
    if pruned:
        with open(meta, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    return pruned


STD_FLOOR = 1e-6


def floor_latent_std(stats: Path, floor: float = STD_FLOOR) -> list[str]:
    """Replace (near-)zero latent std with 1 so PERSIST's `(x - mean) / std` stays finite.

    The `no3d` labels are one constant grid, so every voxel latent is identical and
    `compute_latent_stats.py` writes std = 0 for those channels. Returns the kinds touched.
    """
    stats = Path(stats)
    d = dict(np.load(stats))
    touched = []
    for kind in LATENT_KINDS:
        std = d[f"{kind}_std"]
        bad = std < floor
        if bad.any():
            d[f"{kind}_std"] = np.where(bad, 1.0, std).astype(std.dtype)
            touched.append(kind)
    if touched:
        np.savez(stats, **d)
    return touched


def trained_checkpoints(
    train_dir: Path, pixel_vae: Path, step: int | None = None
) -> dict[str, Path]:
    """run_inference's `--checkpoints.<key>` paths for a finished train dir.

    accelerate saves a trainer's models in ModuleDict order: model.safetensors, model_1.safetensors.
    `step` picks the same intermediate checkpoint of every component.
    """

    def ck(comp: str, i: int = 0) -> Path:
        return latest_checkpoint(Path(train_dir) / comp, step) / (
            "model.safetensors" if i == 0 else f"model_{i}.safetensors"
        )

    return {
        "voxel_encoder": ck("vae_voxel"),
        "voxel_decoder": ck("vae_voxel", 1),
        "pixel_vae": Path(pixel_vae),
        "camera_model": ck("camera"),
        "voxel_denoiser": ck("diffuser_voxel"),
        "pixel_denoiser": ck("diffuser_pixel"),
        "voxel_class_embedder": ck("diffuser_pixel", 1),
    }


def _rewrite_defaults(text: str, cls_name: str, values: dict) -> str:
    """Replace the default of each named field inside one dataclass block of model_configs.py."""
    m = re.search(rf"^class {cls_name}\b.*?(?=^(?:@dataclass|class |###)|\Z)", text, re.S | re.M)
    assert m, f"{cls_name} not found in model_configs.py"
    block = m.group(0)
    for field, value in values.items():
        pat = re.compile(rf"^(\s+{field}\s*:\s*[^=\n]+?=\s*)([^#\n]+?)(\s*(?:#.*)?)$", re.M)
        block, n = pat.subn(lambda mm, v=value: f"{mm.group(1)}{v!r}{mm.group(3)}", block, count=1)
        assert n == 1, f"{cls_name}.{field} has no default line to rewrite"
    return text[: m.start()] + block + text[m.end() :]


def write_pipeline(src: Path, dst: Path, shape: DataShape, latent_stats: Path) -> Path:
    """A pipeline folder for run_inference: published samplers, our shapes, our latent stats."""
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src / "pipeline.json").read_text())
    st = np.load(latent_stats)
    cfg["args"]["latent_normalization_stats"] = {
        "voxel": {"mean": st["voxel_mean"].tolist(), "std": st["voxel_std"].tolist()},
        "pixel": {"mean": st["pixel_mean"].tolist(), "std": st["pixel_std"].tolist()},
    }
    (dst / "pipeline.json").write_text(json.dumps(cfg, indent=2))
    text = (src / "model_configs.py").read_text()
    for cls_name, values in overrides(shape, load_model_configs(src)).items():
        text = _rewrite_defaults(text, cls_name, values)
    (dst / "model_configs.py").write_text(text)
    # the rewritten file must agree with the flags the trainers were given
    mod = load_model_configs(dst)
    for cls_name, values in overrides(shape, mod).items():
        got = getattr(mod, cls_name)()
        for k, v in values.items():
            assert getattr(got, k) == v, (cls_name, k, getattr(got, k), v)
    return dst
