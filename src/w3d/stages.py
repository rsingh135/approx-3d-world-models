"""Pipeline stages dispatched by `w3d run` (called from run.sh). Each stage is idempotent and
cached; a `.done` marker means the output directory is complete."""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from w3d import config as C
from w3d import persist_train as PT
from w3d import pixel_vae as PV
from w3d.envs.base import adapter, iter_dir
from w3d.label_eval import metrics as LM
from w3d.labels import variants
from w3d.schema import LabelClasses
from w3d.summary import Summary

PERSIST_DIR = Path(
    os.environ.get("PERSIST_DIR", Path(__file__).resolve().parents[2] / "third_party/PERSIST")
)
SPLITS = ("train", "val", "test")


def release_gpu() -> None:
    """Hand cached GPU memory back to the driver between stages.

    The label backends run in this process (DA3 reserves ~15 GB, DINOv2 ~1.3 GB) and PyTorch keeps
    their freed blocks reserved; the accelerate trainers are subprocesses that cannot use them.
    luanti-V3 run 946a39d3 (A100 40GB) OOMed in the pixel denoiser at step 1224 for exactly this
    reason: 24.5 GB trainer + 14.9 GB still held here.
    """
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _done(d: Path) -> bool:
    return (d / ".done").exists()


def _mark(d: Path) -> None:
    (d / ".done").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))


def _log(msg: str) -> None:
    print(f"[w3d {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- collect
# envs whose collect needs a simulator image (built by slurm/setup_env.sh --images)
CONTAINER_ENVS = {"luanti": "luanti.sif", "habitat": "habitat.sif", "carla": "carla.sif"}


def _needs_container(cfg: dict) -> bool:
    if os.environ.get("W3D_IN_CONTAINER") or cfg["env"] not in CONTAINER_ENVS:
        return False
    # Luanti data that already exists on disk (HF sample / prior generation) needs no simulator
    return not (cfg["env"] == "luanti" and cfg["env_cfg"].get("source") != "craftium")


DOCKER_IMAGES = {"carla": ("w3d-carla:0.9.15", "carla.Dockerfile")}


def _container_cmd(cfg: dict) -> list[str]:
    """Command that runs this config's collect stage inside its simulator image.

    Apptainer (`$W3D_SIF_DIR/<env>.sif`) on the Princeton clusters; Docker where Apptainer is
    absent (the AWS Deep Learning AMI ships Docker with the NVIDIA runtime). The Docker image is
    built from containers/<env>.Dockerfile on first use, which mirrors the .def recipe.
    """
    root = Path(__file__).resolve().parents[2]
    cache = str(C.cache_root())
    w3d_root = os.environ.get("W3D_ROOT", cache)
    entry = ["bash", str(root / "containers/entry.sh"), cfg["env"], cfg["_path"]]
    if shutil.which("apptainer"):
        sif = Path(os.environ["W3D_SIF_DIR"]) / CONTAINER_ENVS[cfg["env"]]
        return [
            "apptainer",
            "exec",
            "--nv",
            "--cleanenv",
            "--bind",
            f"{cache},{w3d_root},{root}",
            "--env",
            f"W3D_CACHE={cache},W3D_IN_CONTAINER=1",
            str(sif),
            *entry,
        ]
    if cfg["env"] not in DOCKER_IMAGES or not shutil.which("docker"):
        raise RuntimeError(f"{cfg['env']} needs apptainer or a Docker image; neither is available")
    tag, dockerfile = DOCKER_IMAGES[cfg["env"]]
    if subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode:
        _log(f"building {tag} from containers/{dockerfile}")
        subprocess.run(
            [
                "docker",
                "build",
                "-t",
                tag,
                "-f",
                str(root / "containers" / dockerfile),
                str(root / "containers"),
            ],
            check=True,
        )
    mounts = []
    for d in dict.fromkeys([cache, w3d_root, str(root), str(Path(cfg["_path"]).resolve().parent)]):
        mounts += ["-v", f"{d}:{d}"]
    return [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--net",
        "host",  # entry.sh talks to the CARLA server on 127.0.0.1
        "-e",
        "NVIDIA_DRIVER_CAPABILITIES=all",  # graphics + compute: CARLA renders with Vulkan
        "--user",
        f"{os.getuid()}:{os.getgid()}",  # episodes land in the host cache owned by the host user
        "-e",
        "HOME=/tmp",
        "-e",
        f"W3D_CACHE={cache}",
        "-e",
        "W3D_IN_CONTAINER=1",
        *mounts,
        tag,
        *entry,
    ]


def collect(cfg: dict, S: Summary) -> None:
    pending = [s for s in SPLITS if cfg["data"].get(s) and not _done(C.episodes_dir(cfg, s))]
    if pending and _needs_container(cfg):
        cmd = _container_cmd(cfg)
        _log(" ".join(cmd))
        tries = int(cfg.get("collect_container_attempts", 3))
        for attempt in range(1, tries + 1):
            # A fresh container clears whatever wedged the simulator in the last one (CARLA
            # w3d-carla-v0s: after two segfaults no restarted server answered RPCs). Saved
            # episodes are kept, so each attempt resumes where the last stopped.
            if subprocess.run(cmd).returncode == 0:
                break
            _log(f"collect container failed (attempt {attempt}/{tries})")
        else:
            raise RuntimeError(f"collect container failed {tries} times")
    mod = adapter(cfg["env"])
    for split in SPLITS:
        n = cfg["data"].get(split, 0)
        if not n:
            continue
        d = C.episodes_dir(cfg, split)
        if not _done(d):
            _log(f"collect {cfg['env']}/{split}: {n} episodes -> {d}")
            d.mkdir(parents=True, exist_ok=True)
            mod.collect(C.split_env_cfg(cfg, split), d, split, n, cfg["data"].get("seed", 0))
            _mark(d)
        eps = list(d.glob("*.npz"))
        S.metric("collect", {f"{split}_episodes": len(eps)})
        S.artifact(f"episodes_{split}", d)


# --------------------------------------------------------------------------- labels
def _codebook(cfg: dict):
    spec = variants.resolve(cfg["label"])
    if spec["semantics"] != "dino":
        return None, None
    from w3d.labels.semantics import DinoFeaturizer, fit_codebook

    sc = cfg.get("semantics", {})
    feat = DinoFeaturizer(sc.get("model", "dinov2_vitb14"), sc.get("resolution", 224))
    path = C.cache_root() / "codebooks" / f"{C.digest(C.codebook_key(cfg))}.npy"
    if not path.exists():
        _log(f"fitting DINOv2 codebook k={sc.get('k', 64)}")
        feats = [
            feat(t.rgb[:: sc.get("frame_stride", 8)])
            for t in iter_dir(C.episodes_dir(cfg, "train"), sc.get("fit_episodes", 50))
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        # seeded by the data seed, like its cache key: labels are a function of the data alone
        # and `seed` varies only training
        np.save(path, fit_codebook(feats, sc.get("k", 64), seed=cfg["data"].get("seed", 0)))
    return feat, np.load(path)


def labels(cfg: dict, S: Summary) -> None:
    feat, cb = None, None
    # `labels.splits` limits which splits get labels (e.g. [test] for a label-quality check that
    # never trains); default all splits with episodes
    only = cfg.get("labels", {}).get("splits")
    for split in SPLITS:
        if not cfg["data"].get(split) or (only is not None and split not in only):
            continue
        d = C.labels_dir(cfg, split)
        if _done(d):
            S.artifact(f"labels_{split}", d)
            continue
        if feat is None and cb is None:
            feat, cb = _codebook(cfg)
        d.mkdir(parents=True, exist_ok=True)
        t0, n = time.time(), 0
        for traj in iter_dir(C.episodes_dir(cfg, split)):
            out = d / f"{traj.episode_id}.npz"
            if out.exists():
                continue
            lab, origin, cams, dp = variants.build(traj, cfg["label"], feat, cb)
            extra = {}
            spec = variants.resolve(cfg["label"])
            if dp is not None and spec["depth"]["backend"] != "gt":
                extra["est_depth"] = dp.depth.astype(np.float16)
            if dp is not None and dp.w2c is not None and spec["pose"] == "est":
                extra["est_w2c"] = dp.w2c  # also pose_backend rungs (GT depth, estimated pose)
            np.savez_compressed(
                out, labels=lab, origin=origin, w2c=cams["w2c"], K=cams["K"], **extra
            )
            n += 1
        _mark(d)
        S.metric("labels", {f"{split}_built": n, f"{split}_sec": round(time.time() - t0, 1)})
        S.artifact(f"labels_{split}", d)
    k = cfg.get("semantics", {}).get("k", 64)
    first = next(iter_dir(C.episodes_dir(cfg, "train"), 1))
    S.metric("labels", {"num_classes": variants.num_classes(cfg["label"], first, k)})


# --------------------------------------------------------------------------- label_eval
HEADLINE_LABEL_KEYS = (
    "surf_f",
    "surf_precision",
    "surf_recall",
    "depth_absrel",
    "pose_ate",
    "pose_rot_err_deg",
    "camera_inside_node_frac",
)


def _camera_inside_fraction(traj) -> float:
    """Fraction of frames whose camera centre lies in a GT-occupied voxel (water, plants, ...).

    Those frames are where the engine's own grid and a vision estimator disagree about what
    occludes; a high value flags levels whose label-quality numbers should be read with care.
    """
    c = -np.einsum("tji,tj->ti", traj.w2c[:, :3, :3], traj.w2c[:, :3, 3])
    v = np.floor(c / traj.voxel_size).astype(np.int64) - traj.gt_grid_origin
    dims = np.asarray(traj.grid_dims)
    ok = ((v >= 0) & (v < dims)).all(1)
    if not ok.any():
        return float("nan")
    t = np.flatnonzero(ok)
    cls = traj.gt_grid[t, v[ok, 0], v[ok, 1], v[ok, 2]]
    return float(np.mean(cls >= LabelClasses.OCC_UNLABELED))


def label_eval(cfg: dict, S: Summary) -> None:
    split = cfg.get("label_eval", {}).get("split", "val")
    limit = cfg.get("label_eval", {}).get("episodes")
    agg: dict[str, list[float]] = {}
    per_episode: dict[str, dict[str, float]] = {}
    for traj in iter_dir(C.episodes_dir(cfg, split), limit):
        z = np.load(C.labels_dir(cfg, split) / f"{traj.episode_id}.npz")
        m = {}
        if traj.gt_grid is not None:
            visible = None
            if traj.depth is not None:
                visible, _, _, _ = variants.build(traj, {"preset": "V2", "semantics": "none"})
            m.update(
                LM.grid_metrics(
                    z["labels"], z["origin"], traj.gt_grid, traj.gt_grid_origin, visible
                )
            )
        if "est_depth" in z and traj.depth is not None:
            m.update(LM.depth_metrics(z["est_depth"].astype(np.float32), traj.depth))
        if "est_w2c" in z:
            m.update(LM.pose_metrics(z["est_w2c"], traj.w2c))
        if traj.gt_grid is not None:
            m["camera_inside_node_frac"] = _camera_inside_fraction(traj)
        for k, v in m.items():
            agg.setdefault(k, []).append(v)
        per_episode[traj.episode_id] = {k: float(m[k]) for k in HEADLINE_LABEL_KEYS if k in m}
    S.metric("label_eval", {k: float(np.nanmean(v)) for k, v in agg.items()})
    S.metric("label_eval", {f"{k}_median": float(np.nanmedian(v)) for k, v in agg.items()})
    S.metric(
        "label_eval", {"episodes": len(next(iter(agg.values()), [])), "per_episode": per_episode}
    )


# --------------------------------------------------------------------------- export
def export(cfg: dict, S: Summary) -> None:
    from w3d.persist_export import export as do_export

    root = C.export_dir(cfg)
    k = cfg.get("semantics", {}).get("k", 64)
    for split, val_frac in (("train", 0.05), ("test", 1.0)):
        if not cfg["data"].get(split):
            continue
        out = root / split
        if _done(out):
            continue
        ld = C.labels_dir(cfg, split)
        first = next(iter_dir(C.episodes_dir(cfg, split), 1))
        nc = variants.num_classes(cfg["label"], first, k)

        def items(ld=ld, split=split):
            for traj in iter_dir(C.episodes_dir(cfg, split)):
                z = np.load(ld / f"{traj.episode_id}.npz")
                yield traj, z["labels"], z["origin"], {"w2c": z["w2c"], "K": z["K"]}

        do_export(items(), out, nc, first.grid_dims, val_fraction=val_frac)
        _mark(out)
    S.artifact("persist_dataset", root)


# --------------------------------------------------------------------------- train
def _accelerate(script: str, args: list[str], gpus: int) -> None:
    cmd = ["accelerate", "launch", "--mixed_precision", "bf16", "--num_processes", str(gpus)]
    if gpus > 1:
        cmd.append("--multi_gpu")
    cmd += [script, *map(str, args)]
    _log(" ".join(cmd))
    subprocess.run(cmd, cwd=PERSIST_DIR, check=True)


def _persist(script: str, args: list, env: dict | None = None) -> None:
    cmd = [sys.executable, script, *map(str, args)]
    _log(" ".join(cmd))
    subprocess.run(cmd, cwd=PERSIST_DIR, check=True, env={**os.environ, **(env or {})})


def _data_shape(cfg: dict) -> PT.DataShape:
    """What the export fixes about the architecture (class vocabulary, grid, actions, frames)."""
    from w3d.persist_export import action_bits

    first = next(iter_dir(C.episodes_dir(cfg, "train"), 1))
    k = cfg.get("semantics", {}).get("k", 64)
    dims = tuple(first.grid_dims)
    assert len(set(dims)) == 1, f"PERSIST's voxel models need a cubic grid, got {dims}"
    return PT.DataShape(
        num_classes=variants.num_classes(cfg["label"], first, k),
        grid=dims[0],
        action_dim=action_bits(first).shape[1],
        frame_hw=tuple(first.rgb.shape[1:3]),
    )


def _pipeline_src(cfg: dict) -> Path:
    return PERSIST_DIR / cfg.get("train", {}).get("pipeline", "pipelines/persist_S_pipeline")


def pixel_vae(cfg: dict, S: Summary) -> None:
    """Fine-tune the pixel VAE on this env's frames when `train.components.vae_pixel.finetune`."""
    gpus = int(os.environ.get("SLURM_GPUS_ON_NODE", cfg.get("train", {}).get("gpus", 1)))
    PV.stage(cfg, S, _pipeline_src(cfg), gpus)


TRAIN_ORDER = ("vae_voxel", "vae_pixel", "latents", "diffuser_voxel", "camera", "diffuser_pixel")
TRAIN_SCRIPTS = {
    "vae_voxel": "train_scripts/train_vae_voxel.py",
    "vae_pixel": "train_scripts/train_vae_pixel.py",
    "diffuser_voxel": "train_scripts/train_diffuser_voxel.py",
    "camera": "train_scripts/train_transformer_camera.py",
    "diffuser_pixel": "train_scripts/train_diffuser_pixel.py",
}


# Loader threads for encode_pixel_latents.py (PERSIST default 8). Each thread decodes a whole
# rgb.mp4 through torchvision/ffmpeg; with 8 in flight on a 16-vCPU pod ffmpeg's swscale failed
# with "Resource temporarily unavailable" for 33 of 48 levels, and the script logs the error and
# skips the level instead of failing (luanti-V0-retrain run d8849724). 2 threads encode 33
# levels in 3 min without errors, so the cap costs nothing against hours of training.
PIXEL_ENCODE_WORKERS = 2


def train(cfg: dict, S: Summary) -> None:
    """Train PERSIST components on the exported dataset, in dependency order.

    The architecture comes from the pipeline folder (`train.pipeline`, default the published S
    variant) with the dataset-dependent fields set from our export (see persist_train). Each
    `train.components.<comp>.args` list goes verbatim to that trainer's tyro CLI after ours
    (steps, batch size, ...). `pretrained: true` takes PERSIST-team's weights instead (the pixel
    VAE, which never sees 3D labels). `latents` pre-encodes the dataset with the trained voxel
    encoder and the pixel VAE, then computes the normalisation statistics; the finished train dir
    also holds a `pipeline/` folder that `eval` passes to run_inference.
    """
    tc = cfg["train"]
    data = C.export_dir(cfg) / "train"
    out = C.train_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    gpus = int(os.environ.get("SLURM_GPUS_ON_NODE", tc.get("gpus", 1)))
    shape = _data_shape(cfg)
    src = _pipeline_src(cfg)
    S.metric(
        "train",
        {"num_classes": shape.num_classes, "grid": shape.grid, "action_dim": shape.action_dim},
    )
    pruned = PT.prune_corrupt_latents(data)
    if pruned:  # a crashed encode left unreadable files: redo those levels and the statistics
        S.note(f"train/latents: re-encoding unreadable latents {pruned}")
        (out / "latents" / ".done").unlink(missing_ok=True)
    for comp in TRAIN_ORDER:
        spec = tc["components"].get(comp)
        if spec is None or spec.get("pretrained") or spec.get("finetune"):
            continue  # finetune: the pixel_vae stage, cached per env rather than per label rung
        cdir = out / comp
        if _done(cdir):
            continue
        cdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        if comp == "latents":
            enc = PT.latest_checkpoint(out / "vae_voxel") / "model.safetensors"
            common = ["--output_dir", data, "--mixed_precision", "bf16"]
            _persist(
                "dataset_toolkits/encode_voxel_latents.py",
                [*common, "--model_path", enc, *PT.voxel_encoder_args(shape, src)],
            )
            _persist("dataset_toolkits/build_metadata.py", ["--output_dir", data, "--from_file"])
            _persist(
                "dataset_toolkits/encode_pixel_latents.py",
                [
                    *common,
                    "--model_path",
                    PV.weights(cfg),
                    *PT.pixel_encoder_args(shape, src),
                    "--max-workers",
                    str(PIXEL_ENCODE_WORKERS),
                ],
            )
            _persist("dataset_toolkits/build_metadata.py", ["--output_dir", data, "--from_file"])
            missing = PT.missing_latents(data)
            if missing:  # a level the encoder skipped after a decode error (logged, not raised)
                raise RuntimeError(f"latents missing for {missing}; see the encoder log above")
            _persist(
                "dataset_toolkits/compute_latent_stats.py",
                ["--dataset_path", data, "--process_pixel", "--process_voxel"],
            )
            floored = PT.floor_latent_std(data / "latent_stats.npz")
            if floored:  # constant latents (the no3d grid): std 0 would normalise to NaN
                S.note(f"train/latents: zero-std {floored} latent channels normalised with std 1")
        else:
            dec = (
                PT.latest_checkpoint(out / "vae_voxel") / "model_1.safetensors"
                if comp == "diffuser_pixel"
                else None
            )
            args = PT.component_args(
                comp,
                shape,
                src,
                spec.get("args", []),
                data=data,
                out_dir=cdir,
                seed=cfg["seed"],
                voxel_decoder_ckpt=dec,
            )
            if "--i-val" in args and "--i-val" not in spec.get("args", []):
                S.note(f"train/{comp}: validation split smaller than the batch; validation off")
            _accelerate(TRAIN_SCRIPTS[comp], args, gpus)
            PT.drop_optimizer_state(PT.latest_checkpoint(cdir))  # no save = failed run
        S.metric("train", {f"{comp}_sec": round(time.time() - t0, 1)})
        _mark(cdir)
    PT.write_pipeline(src, out / "pipeline", shape, data / "latent_stats.npz")
    S.artifact("train_dir", out)


# --------------------------------------------------------------------------- eval
def eval_(cfg: dict, S: Summary) -> None:
    """Roll out the test split and score it.

    `eval.checkpoint_steps` (list of ints, default: the final checkpoint only) scores extra
    checkpoints of this node's train stage under `eval/ckpt<step>/...`: the convergence check for
    the ladder (A2 showed the denoisers' val loss still moving at 20k steps, so the headline is
    pre-registered as the final checkpoint and earlier ones show whether the ordering is stable).
    """
    ec = cfg["eval"]
    steps = [None] + [int(x) for x in ec.get("checkpoint_steps", []) if x is not None]
    if steps[1:] and ec.get("checkpoints") != "trained":
        raise ValueError("eval.checkpoint_steps needs eval.checkpoints: trained")
    oab = ec.get("out_and_back")
    for step in steps:
        prefix = "" if step is None else f"ckpt{step}/"
        if not ec.get("out_and_back_only"):
            _eval_checkpoint(cfg, S, step, prefix)
        if oab:
            lens = oab.get("out_len", 128)
            for n in lens if isinstance(lens, list) else [lens]:
                _eval_out_and_back(cfg, S, step, prefix, int(n))


def _eval_checkpoint(cfg: dict, S: Summary, step: int | None, prefix: str) -> None:
    import imageio.v3 as iio

    from w3d.eval import metrics as EM
    from w3d.labels import estimators

    ec = cfg["eval"]
    data = C.export_dir(cfg) / "test"
    roll = (
        C.cache_root()
        / "rollouts"
        / C.digest(
            {
                "ckpt": ec.get("checkpoints"),
                "data": str(data),
                "train": str(C.train_dir(cfg)),
                "ec": {k: v for k, v in ec.items() if k != "checkpoint_steps"},
                **({"step": step} if step is not None else {}),
            }
        )
    )
    if not _done(roll):
        _rollout(cfg, data, roll, step, int(ec.get("num_frames", 256)))

    lp = EM.LPIPS() if ec.get("lpips", True) else None
    rv = ec.get("revisit", {})
    fid: dict[str, list] = {}
    decay: dict[tuple, list] = {}
    geo: dict[str, list] = {}
    per_level: dict[str, dict] = {}  # episode id -> its own metrics, for paired tests over levels
    for traj in iter_dir(C.episodes_dir(cfg, "test"), ec.get("episodes")):
        path = roll / f"{ec.get('pipeline_variant', 'S')}_{traj.episode_id}.mp4"
        if not path.exists():
            continue
        pred = iio.imread(path, plugin="pyav")
        T = min(len(pred), traj.T)
        pred = pred[:T]
        gt = _resize(traj.rgb[:T], pred.shape[1:3])
        row = EM.frame_fidelity(pred, gt, ec.get("horizons", (16, 64, 256)), lp)
        for k, v in row.items():
            fid.setdefault(k, []).append(v)
        rev = EM.find_revisits(
            traj.w2c[:T],
            rv.get("radius_voxels", 4) * traj.voxel_size,
            rv.get("max_angle_deg", 30.0),
            rv.get("min_gap", 16),
        )
        for r in EM.memory_decay(pred, gt, rev, lpips_fn=lp):
            decay.setdefault((r["gap_lo"], r["gap_hi"]), []).append(r)
        gb = ec.get("geometry_backend")
        if gb:
            sub = type(traj)(
                **{
                    **traj.__dict__,
                    "rgb": pred,
                    "K": traj.K[:T],
                    "w2c": traj.w2c[:T],
                    "actions": traj.actions[:T],
                    "depth": None,
                    "semantics": None,
                    "gt_grid": None,
                    "gt_grid_origin": None,
                }
            )
            dp = estimators.estimate(sub, **gb, gt_pose=True)  # rollouts have known cameras
            if traj.depth is not None:
                for k, v in LM.depth_metrics(dp.depth, traj.depth[:T]).items():
                    geo.setdefault(k, []).append(v)
                    row[f"geo_{k}"] = v
            if dp.w2c is not None:
                for k, v in LM.pose_metrics(dp.w2c, traj.w2c[:T]).items():
                    geo.setdefault(k, []).append(v)
                    row[f"geo_{k}"] = v
        per_level[traj.episode_id] = {k: float(v) for k, v in row.items()}
    S.metric("eval", {f"{prefix}{k}": float(np.mean(v)) for k, v in fid.items()})
    S.metric("eval", {f"{prefix}geo_{k}": float(np.nanmean(v)) for k, v in geo.items()})
    curve = []
    for (lo, hi), rows in sorted(decay.items()):
        n = sum(r["n"] for r in rows)
        keys = [k for k in rows[0] if k not in ("gap_lo", "gap_hi", "n")]
        curve.append(
            {
                "gap_lo": lo,
                "gap_hi": hi,
                "n": n,
                **{k: float(sum(r[k] * r["n"] for r in rows) / n) for k in keys},
            }
        )
    S.metric("eval", {f"{prefix}memory_decay": curve, f"{prefix}per_level": per_level})
    (roll / "per_level.json").write_text(json.dumps(per_level, indent=1, sort_keys=True))
    S.artifact(f"{prefix}rollouts", roll)


def _rollout(
    cfg: dict, data: Path, roll: Path, step: int | None, num_frames: int, native: bool = True
) -> None:
    """Roll this node's (or the pretrained) model out on the exported dataset `data` into `roll`.

    `native=False` always uses `data`, even when `eval.native_dataset` is set (derived test sets)."""
    ec = cfg["eval"]
    args = [
        sys.executable,
        "-m",
        # oracle_voxels: the recorded map at every frame instead of generated ones (w3d.persist_oracle)
        "w3d.persist_oracle" if ec.get("oracle_voxels") else "scripts.run_inference",
        "--num-frames",
        str(num_frames),
        "--output-dir",
        str(roll),
        "--pipeline-variant",
        ec.get("pipeline_variant", "S"),
    ]
    if native and ec.get("native_dataset"):
        # A/B against our export: roll out from PERSIST's own released dataset on the same
        # episode ids, so any difference is our exporter's doing (needs the repo in HF cache)
        ids = [t.episode_id for t in iter_dir(C.episodes_dir(cfg, "test"), ec.get("episodes"))]
        args += ["--dataset-repo", ec["native_dataset"], "--eval-instances", ",".join(ids)]
    else:
        args += ["--dataset-path", str(data)]
    if ec.get("checkpoints") == "pretrained":
        args += ["--checkpoints-namespace", "PERSIST-team"]
    elif ec.get("checkpoints") == "trained":
        # this node's train stage: its checkpoints and its rewritten pipeline folder
        tdir = C.train_dir(cfg)
        for k, v in PT.trained_checkpoints(tdir, PV.weights(cfg), step=step).items():
            args += [f"--checkpoints.{k.replace('_', '-')}", str(v)]
        args += ["--pipeline-path", str(tdir / "pipeline")]
    else:
        for k, v in ec["checkpoints"].items():
            args += [f"--checkpoints.{k}", str(C.train_dir(cfg) / v)]
    args += ec.get("args", [])
    _log(" ".join(args))
    subprocess.run(args, cwd=PERSIST_DIR, check=True)
    _mark(roll)


def _eval_out_and_back(cfg: dict, S: Summary, step: int | None, prefix: str, n: int) -> None:
    """Out-and-back memory test on the test split (w3d.eval.out_and_back): every test path is
    played forward for `n` frames and retraced backwards, with no new recording."""
    import imageio.v3 as iio

    from w3d.eval import metrics as EM
    from w3d.eval import out_and_back as OAB
    from w3d.persist_export import export as do_export

    ec = cfg["eval"]
    inverse = OAB.INVERSES[cfg["env"]]
    data = C.export_dir(cfg) / f"test-oab{n}"
    if not _done(data):
        ld = C.labels_dir(cfg, "test")
        first = next(iter_dir(C.episodes_dir(cfg, "test"), 1))
        k = cfg.get("semantics", {}).get("k", 64)

        def items():
            for traj in iter_dir(C.episodes_dir(cfg, "test"), ec.get("episodes")):
                z = np.load(ld / f"{traj.episode_id}.npz")
                new, idx = OAB.make(traj, n, inverse)
                cams = {"w2c": z["w2c"][idx], "K": z["K"][idx]}
                yield new, z["labels"][idx], z["origin"][idx], cams

        nc = variants.num_classes(cfg["label"], first, k)
        do_export(items(), data, nc, first.grid_dims, val_fraction=1.0)
        _mark(data)
    roll = (
        C.cache_root()
        / "rollouts"
        / C.digest(
            {
                "ckpt": ec.get("checkpoints"),
                "data": str(data),
                "train": str(C.train_dir(cfg)),
                "oab": n,
                **({"step": step} if step is not None else {}),
                **({"oracle_voxels": True} if ec.get("oracle_voxels") else {}),
            }
        )
    )
    if not _done(roll):
        _rollout(cfg, data, roll, step, 2 * n - 1, native=False)

    lp = EM.LPIPS() if ec.get("lpips", True) else None
    fid: dict[str, list] = {}
    curve: dict[tuple, list] = {}
    for traj in iter_dir(C.episodes_dir(cfg, "test"), ec.get("episodes")):
        new, _ = OAB.make(traj, n, inverse)
        path = roll / f"{ec.get('pipeline_variant', 'S')}_{new.episode_id}.mp4"
        if not path.exists():
            continue
        pred = iio.imread(path, plugin="pyav")
        T = min(len(pred), new.T)
        pred, gt = pred[:T], _resize(new.rgb[:T], pred.shape[1:3])
        for k, v in EM.frame_fidelity(pred, gt, ec.get("horizons", (16, 64, 256)), lp).items():
            fid.setdefault(k, []).append(v)
        # gap bins scale with the path: (0, 32, 64, 128, 256) for n = 128
        bins = (0, n // 4, n // 2, n, 2 * n)
        for r in OAB.scores(pred, gt, n, bins=bins, lpips_fn=lp):
            curve.setdefault((r["gap_lo"], r["gap_hi"]), []).append(r)
    tag = f"{prefix}oab{n}_"
    S.metric("eval", {f"{tag}{k}": float(np.mean(v)) for k, v in fid.items()})
    rows = []
    for (lo, hi), rs in sorted(curve.items()):
        tot = sum(r["n"] for r in rs)
        keys = [k for k in rs[0] if k not in ("gap_lo", "gap_hi", "n")]
        rows.append(
            {
                "gap_lo": lo,
                "gap_hi": hi,
                "n": tot,
                **{k: float(sum(r[k] * r["n"] for r in rs) / tot) for k in keys},
            }
        )
    S.metric("eval", {f"{tag}return_leg": rows})
    S.artifact(f"{tag}rollouts", roll)


def _resize(frames: np.ndarray, hw) -> np.ndarray:
    if frames.shape[1:3] == tuple(hw):
        return frames
    from PIL import Image

    return np.stack(
        [np.asarray(Image.fromarray(f).resize((hw[1], hw[0]), Image.BICUBIC)) for f in frames]
    )


# --------------------------------------------------------------------------- smoke
def smoke(cfg: dict, S: Summary) -> None:
    """End-to-end check of the pipeline on tiny data, plus convention invariants.

    Invariants (any failure exits non-zero):
    - episodes validate against the schema
    - V2 labels from GT depth land on GT-occupied voxels (occ_precision >= 0.9): checks camera,
      depth and lattice conventions against the env's independent GT grid. Envs whose GT is a
      multi-view fusion (`meta.gt_kind == "multiview_fused"`, CARLA) get 0.85: dynamic actors
      smear and the fused grid is near-complete, not exact (smoke-carla scored 0.89 with
      surf_precision 0.98, so conventions hold and the gap is the GT itself)
    - label quality degrades monotonically with injected depth noise (gt_noise sweep)
    - PERSIST export writes a dataset with the expected files
    """
    collect(cfg, S)
    eps = list(iter_dir(C.episodes_dir(cfg, "val"), cfg.get("smoke", {}).get("episodes", 2)))
    assert eps, "no val episodes collected"
    for t in eps:
        t.validate()
    checks = {}
    if eps[0].gt_grid is not None and eps[0].depth is not None:
        precs, sp = [], {}
        for noise in (0.0, 0.1, 0.3):
            spec = {
                "preset": "V2",
                "semantics": "none",
                "depth": {
                    "backend": "gt_noise",
                    "depth_rel_std": noise,
                    "depth_frame_scale_std": noise / 2,
                },
            }
            ms = [
                LM.grid_metrics(*variants.build(t, spec)[:2], t.gt_grid, t.gt_grid_origin)
                for t in eps
            ]
            sp[noise] = float(np.mean([m["surf_precision"] for m in ms]))
            if noise == 0.0:
                precs = [m["occ_precision"] for m in ms]
        checks["v2_gt_occ_precision"] = float(np.mean(precs))
        checks.update({f"surf_precision_noise_{k}": v for k, v in sp.items()})
        fused = any(t.meta.get("gt_kind") == "multiview_fused" for t in eps)
        checks["v2_gt_occ_precision_min"] = 0.85 if fused else 0.9
        S.metric("smoke", checks)
        assert checks["v2_gt_occ_precision"] >= checks["v2_gt_occ_precision_min"], (
            f"convention check failed: {checks}"
        )
        assert sp[0.0] >= sp[0.1] >= sp[0.3], f"noise sweep not monotonic: {sp}"
    from w3d.persist_export import export as do_export

    tmp = C.cache_root() / "smoke_export" / cfg["env"]
    shutil.rmtree(tmp, ignore_errors=True)
    t = eps[0]
    lab, origin, cams, _ = variants.build(
        t, {"preset": "V2", "semantics": "none"} if t.depth is not None else "V0"
    )
    do_export([(t, lab, origin, cams)], tmp, LabelClasses.num_classes(0), t.grid_dims)
    for f in (
        "metadata.csv",
        "mt_voxel_classdict.json",
        "dataset_params.json",
        f"voxel_classes/{t.episode_id}.npz",
        f"raw/{t.env}/{t.episode_id}/data.npz",
        f"raw/{t.env}/{t.episode_id}/rgb.mp4",
    ):
        assert (tmp / f).exists(), f"export missing {f}"
    S.metric("smoke", {"export_ok": True, "episodes_checked": len(eps)})


RUNNERS = {
    "collect": collect,
    "labels": labels,
    "label_eval": label_eval,
    "pixel_vae": pixel_vae,
    "export": export,
    "train": train,
    "eval": eval_,
    "smoke": smoke,
}
