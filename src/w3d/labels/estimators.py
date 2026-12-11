"""Depth + camera estimators behind one interface.

Backends:
- `gt`         : ground-truth depth/pose from the trajectory (V0-V2 geometry source).
- `gt_noise`   : GT corrupted by controlled noise (dose-response sweeps; no GPU needed).
- `da3`        : Depth Anything 3 (ByteDance-Seed/Depth-Anything-3), `DepthAnything3.inference`.
- `vggt_omega` : VGGT-Omega (facebookresearch/vggt-omega); gated HF weights, FAIR noncommercial.
- `loopmap`    : LoopMap (facebookresearch/loopmap), VGGT-Omega looped to refine itself; whole
                 trajectory in one pass by default; gated HF weights, FAIR noncommercial.

Multi-view backends run on overlapping chunks; chunks are chained into one trajectory frame
with `chain_chunks` (scale from overlap depth ratio, rigid transform from the first overlap
camera). Output is always expressed in the estimator's own world frame (first frame = identity)
unless `pose_source="gt"` is requested by the label builder.
"""

from __future__ import annotations

import os
import tempfile
import zlib
from dataclasses import dataclass

import numpy as np

from w3d.schema import Trajectory


@dataclass
class DepthPose:
    depth: np.ndarray  # (T, h, w) float32, z-depth
    K: np.ndarray  # (T, 3, 3) at depth resolution
    w2c: np.ndarray | None  # (T, 4, 4) in estimator frame; None if backend is depth-only
    conf: np.ndarray | None = None


def scale_K(K: np.ndarray, src_hw, dst_hw) -> np.ndarray:
    sy, sx = dst_hw[0] / src_hw[0], dst_hw[1] / src_hw[1]
    S = np.diag([sx, sy, 1.0])
    return S @ K


def gt(traj: Trajectory, **_) -> DepthPose:
    assert traj.depth is not None, f"{traj.env} provides no GT depth"
    return DepthPose(traj.depth, traj.K, traj.w2c)


def gt_noise(
    traj: Trajectory,
    depth_rel_std: float = 0.05,
    depth_frame_scale_std: float = 0.02,
    pose_trans_std: float = 0.0,
    pose_rot_std_deg: float = 0.0,
    seed: int = 0,
    **_,
) -> DepthPose:
    """GT with per-pixel log-normal depth noise, per-frame scale error and random-walk pose drift.

    The rng mixes in the episode id so every episode gets its own noise realisation (a shared
    seed gave all 8 ladder levels the identical pose walk, see the pose-noise nodes).
    """
    rng = np.random.default_rng([seed, zlib.crc32(traj.episode_id.encode())])
    base = gt(traj)
    T = traj.T
    pix = np.exp(rng.normal(0, depth_rel_std, base.depth.shape))
    frame = np.exp(rng.normal(0, depth_frame_scale_std, (T, 1, 1)))
    depth = (base.depth * pix * frame).astype(np.float32)
    w2c = base.w2c.copy()
    if pose_trans_std > 0 or pose_rot_std_deg > 0:
        c2w = np.linalg.inv(w2c)
        dt = np.cumsum(rng.normal(0, pose_trans_std, (T, 3)), 0)
        rv = np.cumsum(rng.normal(0, np.radians(pose_rot_std_deg), (T, 3)), 0)
        for i in range(T):
            c2w[i, :3, :3] = _rodrigues(rv[i]) @ c2w[i, :3, :3]
            c2w[i, :3, 3] += dt[i]
        w2c = np.linalg.inv(c2w)
    return DepthPose(depth, base.K, w2c)


def _rodrigues(v: np.ndarray) -> np.ndarray:
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def chunk_ranges(T: int, chunk: int, overlap: int) -> list[tuple[int, int]]:
    assert 0 <= overlap < chunk
    out, s = [], 0
    while True:
        e = min(s + chunk, T)
        out.append((s, e))
        if e == T:
            return out
        s = e - overlap


def _centers(w2c: np.ndarray) -> np.ndarray:
    return -np.einsum("tji,tj->ti", w2c[:, :3, :3], w2c[:, :3, 3])


def path_scale(
    est_w2c: np.ndarray, gt_w2c: np.ndarray, window: int = 10, min_move: float = 0.5
) -> float:
    """Robust ratio of GT to estimated camera displacement (1.0 when there is no motion).

    Displacements are taken over `window` frames, not single steps: game trajectories move in
    discrete jumps (a step is exactly 0 on most frames) while estimated paths jitter, so a
    per-step ratio is noise. Only windows where the GT moved at least `min_move` (in GT units,
    e.g. half a voxel) count; if none do, the ratio of total path lengths is used.
    """
    ce, cg = _centers(est_w2c), _centers(gt_w2c)
    T = len(cg)
    k = max(1, min(window, T - 1))
    de = np.linalg.norm(ce[k:] - ce[:-k], axis=1)
    dg = np.linalg.norm(cg[k:] - cg[:-k], axis=1)
    ok = (dg >= min_move) & (de > 1e-6)
    if ok.sum() >= 3:
        return float(np.median(dg[ok] / de[ok]))
    tot_e = np.linalg.norm(np.diff(ce, axis=0), axis=1).sum()
    tot_g = np.linalg.norm(np.diff(cg, axis=0), axis=1).sum()
    return float(tot_g / tot_e) if tot_e > 1e-6 and tot_g > 1e-6 else 1.0


def rescale(dp: DepthPose, s: float) -> DepthPose:
    """Multiply the metric scale of a depth+pose estimate by `s` (depth and camera centres)."""
    c2w = np.linalg.inv(dp.w2c)
    c2w[:, :3, 3] *= s
    return DepthPose(dp.depth * s, dp.K, np.linalg.inv(c2w), dp.conf)


def align_scale_to_gt_path(dp: DepthPose, traj: Trajectory) -> DepthPose:
    """Scale an up-to-scale (or badly scaled 'metric') estimate so its camera path matches the
    known trajectory. Used on rungs whose pose is GT: knowing the poses fixes the scale, and the
    estimator's own metric guess is unreliable in synthetic worlds."""
    return rescale(dp, path_scale(dp.w2c, traj.w2c))


def mask_depth(dp: DepthPose, conf_drop: float = 0.0, edge_rel: float = 0.0) -> DepthPose:
    """Mark pixels the fusion should not trust as invalid (depth 0, see geometry.unproject).

    conf_drop: drop the lowest fraction of each frame's valid pixels by estimator confidence.
    edge_rel:  drop the far side of every depth step larger than this fraction of the nearer depth
               between 4-neighbours. Monocular estimators smear block edges into intermediate
               depths ("flying pixels"); those land on the far side of the step, so dropping that
               side removes the smear and a one-pixel rim of true background.
    """
    depth = dp.depth.astype(np.float32).copy()
    if conf_drop > 0:
        assert dp.conf is not None, "conf_drop needs a backend that returns confidence"
        for t in range(len(depth)):
            m = depth[t] > 0
            if m.any():
                thr = np.quantile(dp.conf[t][m], conf_drop)
                depth[t][m & (dp.conf[t] < thr)] = 0
    if edge_rel > 0:
        far = np.zeros(depth.shape, bool)
        for axis in (1, 2):
            a = np.moveaxis(depth, axis, -1)[..., :-1]
            b = np.moveaxis(depth, axis, -1)[..., 1:]
            step = (a > 0) & (b > 0) & (np.abs(a - b) > edge_rel * np.minimum(a, b))
            f = np.moveaxis(far, axis, -1)
            f[..., :-1] |= step & (a > b)
            f[..., 1:] |= step & (b > a)
        depth[far] = 0
    return DepthPose(depth, dp.K, dp.w2c, dp.conf)


def sim3_align_to_gt(dp: DepthPose, traj: Trajectory) -> DepthPose:
    """Remove the gauge of an estimated trajectory: Sim(3) from estimated to GT camera centres
    (Umeyama), applied to the poses, with depth rescaled to match. Puts a pose=est rung into the GT
    world so it can be fused and scored against the GT grid; relative pose error is untouched."""
    from w3d.geometry import apply_sim3_to_w2c, umeyama

    assert dp.w2c is not None, "sim3 alignment needs a backend that predicts pose"
    s, R, t = umeyama(_centers(dp.w2c), _centers(traj.w2c), with_scale=True)
    return DepthPose(dp.depth * s, dp.K, apply_sim3_to_w2c(dp.w2c, s, R, t), dp.conf)


def sky_mask(dp: DepthPose, traj: Trajectory, backend: str = "da3", far: float = 80.0, **kw) -> DepthPose:
    """Drop pixels a second estimator puts beyond `far` metres (sky, far background).

    Some estimators (LoopMap) give sky a finite depth inside the map, so fusion turns the sky into
    walls. `backend` runs on the same frames, its gauge is removed against the GT path like any
    pose=est rung, and pixels it places beyond `far` get depth 0 (invalid, see geometry.unproject).
    Uses only video plus the Sim3 gauge, so the rung stays estimated."""
    ref = sim3_align_to_gt(estimate(traj, backend, gt_pose=False, **kw), traj)
    T, h, w = dp.depth.shape
    H, W = ref.depth.shape[1:]
    yi = np.minimum((np.arange(h) + 0.5) * H / h, H - 1).astype(int)
    xi = np.minimum((np.arange(w) + 0.5) * W / w, W - 1).astype(int)
    far_px = ref.depth[:, yi][:, :, xi] > far
    depth = np.where(far_px, 0, dp.depth).astype(dp.depth.dtype)
    return DepthPose(depth, dp.K, dp.w2c, dp.conf)


def oracle_depth_scale(dp: DepthPose, traj: Trajectory) -> DepthPose:
    """Diagnostic upper bound: rescale each frame's depth by the median GT/estimate ratio over
    valid pixels, so only shape error remains. Poses are left alone (meant for GT-pose rungs)."""
    assert traj.depth is not None, f"{traj.env} provides no GT depth"
    T, H, W = traj.depth.shape
    h, w = dp.depth.shape[1:]
    yi = np.minimum((np.arange(H) + 0.5) * h / H, h - 1).astype(int)
    xi = np.minimum((np.arange(W) + 0.5) * w / W, w - 1).astype(int)
    depth = dp.depth.astype(np.float32).copy()
    for t in range(T):
        p = depth[t][yi][:, xi]
        m = (traj.depth[t] > 0) & (p > 0)
        if m.sum() >= 16:
            depth[t] *= float(np.median(traj.depth[t][m] / p[m]))
    return DepthPose(depth, dp.K, dp.w2c, dp.conf)


def chain_chunks(chunks: list[DepthPose], ranges: list[tuple[int, int]], T: int) -> DepthPose:
    """Stitch per-chunk predictions into one trajectory frame anchored at chunk 0."""
    h, w = chunks[0].depth.shape[1:]
    depth = np.zeros((T, h, w), np.float32)
    K = np.zeros((T, 3, 3))
    w2c = np.zeros((T, 4, 4))
    conf = np.zeros((T, h, w), np.float32) if chunks[0].conf is not None else None
    for i, (c, (s, e)) in enumerate(zip(chunks, ranges, strict=True)):
        cd, cw = c.depth.astype(np.float64), c.w2c.copy()
        if i > 0:
            o = ranges[i - 1][1] - s  # overlap length
            prev = depth[s : s + o]
            ratio = prev[prev > 0] / np.maximum(cd[:o][prev > 0], 1e-6)
            sc = float(np.median(ratio)) if ratio.size else 1.0
            cd = cd * sc
            c2w_new = np.linalg.inv(cw)
            c2w_new[:, :3, 3] *= sc
            # rigid transform that maps new-chunk frame onto the global frame at frame `s`
            G = np.linalg.inv(w2c[s]) @ np.linalg.inv(c2w_new[0])
            cw = np.linalg.inv(G[None] @ c2w_new)
        depth[s:e] = cd
        K[s:e] = c.K
        w2c[s:e] = cw
        if conf is not None:
            conf[s:e] = c.conf
    return DepthPose(depth, K, w2c, conf)


def da3(
    traj: Trajectory,
    model_id: str = "depth-anything/DA3NESTED-GIANT-LARGE-1.1",
    chunk: int = 32,
    overlap: int = 4,
    device: str = "cuda",
    gt_pose: bool = False,
    **_,
) -> DepthPose:
    import torch
    from depth_anything_3.api import DepthAnything3

    model = DepthAnything3.from_pretrained(model_id).to(device=torch.device(device))
    ranges = chunk_ranges(traj.T, chunk, overlap)
    outs = []
    with tempfile.TemporaryDirectory() as tmp:
        paths = _write_frames(traj.rgb, tmp)
        for s, e in ranges:
            p = model.inference(paths[s:e])
            ext = np.asarray(p.extrinsics, np.float64)  # (N, 3, 4) OpenCV w2c
            w2c = np.tile(np.eye(4), (len(ext), 1, 1))
            w2c[:, :3, :] = ext
            dp = DepthPose(
                np.asarray(p.depth, np.float32),
                np.asarray(p.intrinsics, np.float64),
                w2c,
                np.asarray(p.conf, np.float32),
            )
            if gt_pose:  # per-chunk scale from the known camera path: no drift across chunks
                dp = rescale(dp, path_scale(dp.w2c, traj.w2c[s:e]))
            outs.append(dp)
    del model  # return the ~15 GB the model reserved before the next level / stage
    torch.cuda.empty_cache()
    out = chain_chunks(outs, ranges, traj.T)
    return align_scale_to_gt_path(out, traj) if gt_pose else out


def vggt_omega(
    traj: Trajectory,
    checkpoint: str = "",
    repo: str = "facebook/VGGT-Omega",
    filename: str = "vggt_omega_1b_512.pt",
    resolution: int = 512,
    chunk: int = 32,
    overlap: int = 4,
    device: str = "cuda",
    gt_pose: bool = False,
    **_,
) -> DepthPose:
    import torch
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera

    checkpoint = checkpoint or _local_or_download(os.environ.get("VGGT_OMEGA_CKPT", ""), repo, filename)
    model = VGGTOmega().to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    ranges = chunk_ranges(traj.T, chunk, overlap)
    outs = []
    with tempfile.TemporaryDirectory() as tmp:
        paths = _write_frames(traj.rgb, tmp)
        for s, e in ranges:
            imgs = load_and_preprocess_images(paths[s:e], image_resolution=resolution).to(device)
            with torch.inference_mode():
                pred = model(imgs)
            ext, K = encoding_to_camera(pred["pose_enc"], pred["images"].shape[-2:])
            ext = ext[0].float().cpu().numpy()
            w2c = np.tile(np.eye(4), (len(ext), 1, 1))
            w2c[:, :3, :] = ext
            depth = (
                pred["depth"][0].float().cpu().numpy().reshape(len(ext), *pred["images"].shape[-2:])
            )
            conf = pred["depth_conf"][0].float().cpu().numpy().reshape(depth.shape)
            dp = DepthPose(depth, K[0].float().cpu().numpy(), w2c, conf)
            if gt_pose:
                dp = rescale(dp, path_scale(dp.w2c, traj.w2c[s:e]))
            outs.append(dp)
    out = chain_chunks(outs, ranges, traj.T)
    return align_scale_to_gt_path(out, traj) if gt_pose else out


def _gated_download(repo: str, filename: str) -> str:
    """Path of `filename` from HF repo `repo`, downloading it if needed.

    Runs in a child process with HF_HUB_OFFLINE=0: cluster_env.sh sets offline mode for every run
    (Slurm compute nodes have no internet) and huggingface_hub reads it at import, so it cannot be
    lifted in-process. Gated repos need the run's HF token to have been granted access.
    """
    import subprocess
    import sys

    code = "import sys; from huggingface_hub import hf_hub_download as d; print(d(*sys.argv[1:]))"
    out = subprocess.run(
        [sys.executable, "-c", code, repo, filename],
        env={**os.environ, "HF_HUB_OFFLINE": "0"},
        capture_output=True,
        text=True,
    )
    if out.returncode:
        raise RuntimeError(f"download of {repo}/{filename} failed:\n{out.stderr[-2000:]}")
    return out.stdout.strip().splitlines()[-1]


def _local_or_download(path: str, repo: str, filename: str) -> str:
    """A prefetched copy of `filename` (offline cluster nodes) if present, else the HF download.

    A path naming a different file is ignored, so every host loads the same weights."""
    if path and os.path.basename(path) == filename and os.path.isfile(path):
        return path
    return _gated_download(repo, filename)


def _loopmap_to_dp(c2w: np.ndarray, K: np.ndarray, depth: np.ndarray) -> DepthPose:
    """LoopMap pass (OpenCV camera_to_world, inference-grid intrinsics, z-depth) -> DepthPose."""
    return DepthPose(
        np.asarray(depth, np.float32),
        np.asarray(K, np.float64),
        np.linalg.inv(np.asarray(c2w, np.float64)),
    )


def loopmap(
    traj: Trajectory,
    repo: str = "facebook/loopmap",
    checkpoint: str = "",
    max_steps: int = 16,
    cutoff: float = 0.2,
    chunk: int = 0,
    overlap: int = 8,
    memory_efficient: bool = True,
    device: str = "cuda",
    gt_pose: bool = False,
    **_,
) -> DepthPose:
    """LoopMap (facebookresearch/loopmap): VGGT-Omega looped with adaptive stopping.

    chunk=0 reconstructs the whole trajectory in one loop, which is the point of the method (the
    loop corrects drift globally, so no chunk chaining). chunk>0 falls back to overlapping chunks
    chained like the other backends, for sequences that do not fit in memory. Gated HF weights
    (FAIR noncommercial); `checkpoint` loads a local .safetensors instead of `repo`.
    """
    import torch
    from loopmap import AdaptiveStoppingConfig, LoopMapper, MemoryEfficientInference, load_images

    mapper = LoopMapper.from_checkpoint(
        checkpoint or _gated_download(repo, "model.safetensors"), device=device
    )
    if memory_efficient:
        mapper.model.memory_efficient_inference = MemoryEfficientInference()
    stop = AdaptiveStoppingConfig(cutoff=cutoff, max_steps=max_steps)
    ranges = chunk_ranges(traj.T, chunk, overlap) if chunk else [(0, traj.T)]
    outs = []
    with tempfile.TemporaryDirectory() as tmp:
        paths = _write_frames(traj.rgb, tmp)
        for s, e in ranges:
            rec = mapper.loop(load_images(paths[s:e]), adaptive_stopping=stop).stop_result
            r = rec.to_numpy()  # dict of the Reconstruction fields
            dp = _loopmap_to_dp(r["camera_to_world"], r["intrinsics"], r["depth"])
            if gt_pose:
                dp = rescale(dp, path_scale(dp.w2c, traj.w2c[s:e]))
            outs.append(dp)
    del mapper
    torch.cuda.empty_cache()
    out = chain_chunks(outs, ranges, traj.T) if len(outs) > 1 else outs[0]
    return align_scale_to_gt_path(out, traj) if gt_pose else out


def _write_frames(rgb: np.ndarray, d: str) -> list[str]:
    import imageio.v3 as iio

    paths = []
    for i, f in enumerate(rgb):
        p = os.path.join(d, f"{i:06d}.png")
        iio.imwrite(p, f)
        paths.append(p)
    return paths


BACKENDS = {
    "gt": gt,
    "gt_noise": gt_noise,
    "da3": da3,
    "vggt_omega": vggt_omega,
    "loopmap": loopmap,
}


def estimate(traj: Trajectory, backend: str, **kwargs) -> DepthPose:
    if backend not in BACKENDS:
        raise ValueError(f"unknown depth/pose backend {backend!r}; have {sorted(BACKENDS)}")
    return BACKENDS[backend](traj, **kwargs)
