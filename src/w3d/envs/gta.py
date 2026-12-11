"""GTA V driving from the TeFS recordings (no simulator; converts released data).

Source: ostadabbas/Temporal-controlled-Frame-Swap-GTAV-TeFS- (BMVC 2023). Research use only; the
zips are never committed. Each sequence zip holds `<seq>/gta0/cam{0,1}/{data/N.png, depth/N.bin}`
and `<seq>/metadata/N.txt`. We use the left camera (cam0) only.

Conventions, each checked on City01_Day frames 100-149 (scratchpad gta/verify.py):
- Depth: `.bin` is 1920x1080 float32 NDC. TeFS's processDepth.py turns it into distance along the
  pixel ray; z-depth is that times near/|near-plane ray|. Warping the right image into the left
  with z-depth and the 0.54 m baseline gives 27.9 dB at scale 1.0 vs ~19 at x0.8 / x1.25, and the
  ray-distance version 20.6 dB, so z-depth at scale 1 is right. Sky decodes to ~1e5 m.
- Intrinsics (repo Stereo_Calib.txt): fx = fy = 960, cx = 960, cy = 540 at 1920x1080 (hfov 90,
  vfov 59).
- Pose: `cam0 rotation: a b c` in degrees is scipy `from_euler("xyz", [a, b, c])` (extrinsic,
  a = pitch about x, b = roll about y, c = yaw about z) in GTA's camera frame (x right, y forward,
  z up). It reproduces the logged `cam0 direction` exactly, and warping frame t into t+1 with it
  gives 29.9 dB (copying t: 18.8 dB); flipping the roll sign gives 29.2.

Camera speed: the released drives move a constant ~0.41 m per frame, which is the regime where
CARLA failed (0.54 m/frame: rollouts never beat repeating the last frame). We synthesise
`inserts` frames between each recorded pair by depth-based re-rendering from the two neighbours
(5 inserts -> ~0.068 m/frame, CARLA-slow's 0.065). Episode metadata records which frames are
recorded (`meta.recorded`), so metrics can be restricted to them.

Splits: City01 (Day + Night, same route) for train/val; City02_Day, 1.7 km away with no shared
street, for test (an unseen city, like CARLA's held-out town). City02_Night's released zip is
truncated (no central directory) and is not used.

Actions: GTA has no recorded inputs. Speed is constant, so the action is the camera's yaw change
per output frame in 7 bins (`YAW_EDGES`, degrees) plus pitch change in 3 bins.
"""

from __future__ import annotations

import io
import math
import os
import re
import subprocess
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from w3d.envs.base import save_npz
from w3d.schema import ActionSpec, Trajectory

H_SRC, W_SRC = 1080, 1920
NEAR, FAR, FOV_V = 0.01, 600.0, 59.0
FX_SRC, CX_SRC, CY_SRC = 960.0, 960.0, 540.0
SKY_M = 1000.0  # rendering depth for sky / beyond the far plane

YAW_EDGES = np.array([-0.4, -0.15, -0.03, 0.03, 0.15, 0.4])  # deg per output frame
PITCH_EDGES = np.array([-0.05, 0.05])

DEFAULT_SPLITS = {
    "train": [["City01_Day", 0, 2476], ["City01_Night", 0, 2540]],
    "val": [["City01_Day", 0, 2476], ["City01_Night", 0, 2540]],
    "test": [["City02_Day", 0, 2852]],
}


# --------------------------------------------------------------------------- raw access
class _RangeReader(io.RawIOBase):
    """Seekable read-only view of an HTTP(S) object via Range requests (presigned S3 URL)."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(
            urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        ) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        rng = f"bytes={self.pos}-{self.pos + n - 1}"
        for attempt in range(5):
            try:
                with urllib.request.urlopen(
                    urllib.request.Request(self.url, headers={"Range": rng}), timeout=120
                ) as r:
                    d = r.read()
                break
            except OSError:
                if attempt == 4:
                    raise
        b[: len(d)] = d
        self.pos += len(d)
        return len(d)


class Source:
    """One TeFS sequence: a local directory in the zip's layout, a local zip, or an s3:// zip."""

    def __init__(self, raw: str, seq: str):
        self.seq = seq
        if "{account}" in raw:  # keeps the AWS account id out of committed configs
            acct = subprocess.run(
                ["aws", "sts", "get-caller-identity", "--query", "Account", "--output", "text"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            raw = raw.replace("{account}", acct)
        base = f"{raw.rstrip('/')}/{seq}"
        if Path(base).is_dir():
            self.dir, self.zip = Path(raw), None
        else:
            uri = base + ".zip"
            if uri.startswith("s3://"):
                url = subprocess.run(
                    ["aws", "s3", "presign", uri, "--expires-in", "43200"],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip()
                f = io.BufferedReader(_RangeReader(url), 8 << 20)
            else:
                f = open(uri, "rb")
            self.dir, self.zip = None, zipfile.ZipFile(f)

    def read(self, rel: str) -> bytes:
        name = f"{self.seq}/{rel}"
        if self.zip is None:
            return (self.dir / name).read_bytes()
        return self.zip.read(name)

    def meta(self, k: int) -> dict:
        return parse_meta(self.read(f"metadata/{k:06d}.txt").decode("utf-8", "replace"))

    def rgb(self, k: int) -> np.ndarray:
        from PIL import Image

        return np.asarray(
            Image.open(io.BytesIO(self.read(f"gta0/cam0/data/{k:06d}.png"))).convert("RGB")
        )

    def depth(self, k: int) -> np.ndarray:
        ndc = np.frombuffer(self.read(f"gta0/cam0/depth/{k:06d}.bin"), np.float32)
        return ndc_to_z(ndc.reshape(H_SRC, W_SRC))


# --------------------------------------------------------------------------- conversions
_NUM = r"(-?[\d.]+(?:[eE][-+]?\d+)?)"


def parse_meta(text: str) -> dict:
    def vec(key):
        return np.array(
            [float(x) for x in re.search(key + r":\s*" + r"\s+".join([_NUM] * 3), text).groups()]
        )

    return {"pos": vec("cam0 position"), "rot": vec("cam0 rotation"), "dir": vec("cam0 direction")}


def _near_ray_len() -> np.ndarray:
    """|ray to the near plane| per pixel, exactly as TeFS processDepth.py builds it."""
    nch = 2 * NEAR * math.tan(FOV_V * math.pi / 360.0)
    ncw = W_SRC / H_SRC * nch
    x = np.abs(2 * np.arange(W_SRC) / (W_SRC - 1.0) - 1) * ncw / 2
    y = np.abs(2 * np.arange(H_SRC) / (H_SRC - 1.0) - 1) * nch / 2
    return np.sqrt(x[None] ** 2 + y[:, None] ** 2 + NEAR**2)


_NRL = None


def ndc_to_z(ndc: np.ndarray) -> np.ndarray:
    """Raw NDC depth -> z-depth in metres (float32). Sky decodes to ~1e5 m; non-positive -> inf."""
    global _NRL
    if _NRL is None:
        _NRL = _near_ray_len()
    with np.errstate(divide="ignore", invalid="ignore"):
        ray = _NRL / (ndc.astype(np.float64) + NEAR / (2 * FAR) * _NRL)
        z = ray * NEAR / _NRL
    z[~np.isfinite(z) | (z <= 0)] = np.inf
    return z.astype(np.float32)


def c2w_from_meta(m: dict) -> np.ndarray:
    """OpenCV camera-to-world (x right, y down, z forward) in GTA world coordinates (z up)."""
    from scipy.spatial.transform import Rotation

    R = Rotation.from_euler("xyz", m["rot"], degrees=True).as_matrix()
    T = np.eye(4)
    T[:3, :3] = np.stack([R[:, 0], -R[:, 2], R[:, 1]], 1)
    T[:3, 3] = m["pos"]
    return T


def downsample(rgb: np.ndarray, z: np.ndarray, H: int, W: int) -> tuple[np.ndarray, np.ndarray]:
    """Area-resize RGB; take each output pixel's centre depth sample (no mixing across edges)."""
    from PIL import Image

    f = W_SRC // W
    assert W_SRC == f * W and H_SRC == f * H, "output size must divide 1920x1080"
    small = np.asarray(Image.fromarray(rgb).resize((W, H), Image.BOX))
    return small, z[f // 2 :: f, f // 2 :: f].copy()


def intrinsics(H: int, W: int) -> np.ndarray:
    s = W / W_SRC
    return np.array(
        [
            [FX_SRC * s, 0, (CX_SRC + 0.5) * s - 0.5],
            [0, FX_SRC * s, (CY_SRC + 0.5) * s - 0.5],
            [0, 0, 1],
        ]
    )


# --------------------------------------------------------------------------- re-rendering
def interp_pose(Ta: np.ndarray, Tb: np.ndarray, s: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation, Slerp

    rots = Rotation.from_matrix(np.stack([Ta[:3, :3], Tb[:3, :3]]))
    T = np.eye(4)
    T[:3, :3] = Slerp([0, 1], rots)([s]).as_matrix()[0]
    T[:3, 3] = (1 - s) * Ta[:3, 3] + s * Tb[:3, 3]
    return T


def render(
    K: np.ndarray, Tt: np.ndarray, srcs: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]
):
    """Render the view at camera-to-world `Tt` from source frames (rgb, z, c2w, weight).

    Target depth: z-buffer splat of every source's points, small pinholes closed with a 3x3 min
    filter. Colour: each source sampled where its own depth agrees with the target point
    (visibility test), blended by weight. Disocclusions (no source sees the point) take the
    highest-weight source's sample unconditionally. Returns rgb uint8, z float32 (inf = sky/none).
    """
    from scipy.ndimage import map_coordinates, minimum_filter

    H, W = srcs[0][1].shape
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    Tt_inv = np.linalg.inv(Tt)

    zbuf = np.full((H, W), np.inf)
    for _, z, T, _ in srcs:
        zc = np.minimum(z.astype(np.float64), SKY_M)
        P = (ray * zc[..., None]).reshape(-1, 3)
        Q = (Tt_inv[:3, :3] @ (T[:3, :3] @ P.T + T[:3, 3:4]) + Tt_inv[:3, 3:4]).T
        ok = Q[:, 2] > 0.1
        uu = np.round(K[0, 0] * Q[ok, 0] / Q[ok, 2] + K[0, 2]).astype(np.int64)
        vv = np.round(K[1, 1] * Q[ok, 1] / Q[ok, 2] + K[1, 2]).astype(np.int64)
        inb = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
        np.minimum.at(zbuf, (vv[inb], uu[inb]), Q[ok, 2][inb])
    zt = np.where(np.isfinite(zbuf), zbuf, minimum_filter(zbuf, 3))
    zt = np.where(np.isfinite(zt), zt, minimum_filter(zt, 5))
    known = np.isfinite(zt)

    Pw = Tt[:3, :3] @ (ray * np.where(known, zt, SKY_M)[..., None]).reshape(-1, 3).T + Tt[:3, 3:4]
    acc = np.zeros((H, W, 3))
    wsum = np.zeros((H, W))
    best = max(range(len(srcs)), key=lambda i: srcs[i][3])
    fallback = None
    for i, (rgb, z, T, w) in enumerate(srcs):
        Ti = np.linalg.inv(T)
        Q = (Ti[:3, :3] @ Pw + Ti[:3, 3:4]).T.reshape(H, W, 3)
        with np.errstate(divide="ignore", invalid="ignore"):
            su = K[0, 0] * Q[..., 0] / Q[..., 2] + K[0, 2]
            sv = K[1, 1] * Q[..., 1] / Q[..., 2] + K[1, 2]
        front = Q[..., 2] > 0.1
        su = np.where(front, su, -10.0)
        sv = np.where(front, sv, -10.0)
        inb = front & (su > -0.5) & (su < W - 0.5) & (sv > -0.5) & (sv < H - 0.5)
        zs = map_coordinates(
            np.minimum(z, SKY_M).astype(np.float64), [sv, su], order=0, mode="nearest"
        )
        vis = inb & (np.abs(zs - Q[..., 2]) < 0.05 * Q[..., 2] + 0.3)
        col = np.stack(
            [
                map_coordinates(rgb[..., c].astype(np.float64), [sv, su], order=1, mode="nearest")
                for c in range(3)
            ],
            -1,
        )
        acc += col * (vis * w)[..., None]
        wsum += vis * w
        if i == best:
            fallback = col
    out = np.where((wsum > 0)[..., None], acc / np.maximum(wsum, 1e-9)[..., None], fallback)
    zt = np.where(known & (zt < SKY_M * 0.99), zt, np.inf)
    return np.clip(np.round(out), 0, 255).astype(np.uint8), zt.astype(np.float32), wsum > 0


# --------------------------------------------------------------------------- episodes
def pose_actions(c2w: np.ndarray) -> np.ndarray:
    """[yaw bin (7), pitch bin (3)] from the camera's change to the next frame (last repeats)."""
    fwd = c2w[:, :3, 2]
    yaw = np.degrees(np.unwrap(np.arctan2(fwd[:, 1], fwd[:, 0])))
    pitch = np.degrees(np.arcsin(np.clip(fwd[:, 2], -1, 1)))
    dyaw = np.diff(yaw)  # GTA world z up: positive = turning left (counter-clockwise from above)
    dpitch = np.diff(pitch)
    a = np.stack([np.digitize(dyaw, YAW_EDGES), np.digitize(dpitch, PITCH_EDGES)], -1)
    return np.concatenate([a, a[-1:]], 0).astype(np.int64)


def windows(splits: dict, split: str, n: int, real_len: int) -> list[tuple[str, int]]:
    """`n` non-overlapping windows of `real_len` recorded frames, evenly spread over the split's
    ranges. train and val share City01: val takes every k-th window, train the rest."""
    cands = []
    for seq, lo, hi in splits[split]:
        cands += [(seq, s) for s in range(lo, hi - real_len + 1, real_len)]
    if split in ("train", "val") and splits.get("val") == splits.get("train"):
        val = cands[3::8]
        cands = val if split == "val" else [c for c in cands if c not in val]
    if n > len(cands):
        raise ValueError(f"gta {split}: asked for {n} episodes, only {len(cands)} windows")
    idx = np.unique(np.round(np.linspace(0, len(cands) - 1, n)).astype(int))
    return [cands[i] for i in idx]


def build_episode(cfg: dict, raw: str, seq: str, start: int, ep_id: str) -> Trajectory:
    H, W = cfg.get("height", 360), cfg.get("width", 640)
    T_out = cfg.get("episode_len", 400)
    ins = cfg.get("inserts", 5)
    real_len = math.ceil((T_out - 1) / (ins + 1)) + 1
    K = intrinsics(H, W)
    src = Source(raw, seq)
    frames = []
    for k in range(start, start + real_len):
        m = src.meta(k)
        rgb, z = downsample(src.rgb(k), src.depth(k), H, W)
        frames.append((rgb, z, c2w_from_meta(m)))
    rgbs, zs, poses, recorded, cover = [], [], [], [], []

    def _push(rgb, z, T, rec, cov):
        rgbs.append(rgb)
        zs.append(z)
        poses.append(T)
        recorded.append(rec)
        cover.append(cov)

    for i in range(real_len - 1):
        (ra, za, Ta), (rb, zb, Tb) = frames[i], frames[i + 1]
        _push(ra, za, Ta, True, 1.0)
        for j in range(1, ins + 1):
            s = j / (ins + 1)
            Tt = interp_pose(Ta, Tb, s)
            img, z, seen = render(K, Tt, [(ra, za, Ta, 1 - s), (rb, zb, Tb, s)])
            _push(img, z, Tt, False, float(seen.mean()))
    _push(*frames[-1], True, 1.0)
    rgbs, zs, poses = np.stack(rgbs)[:T_out], np.stack(zs)[:T_out], np.stack(poses)[:T_out]
    depth = np.where(zs <= cfg.get("max_depth", 80.0), zs, 0).astype(np.float32)
    steps = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    return Trajectory(
        env="gta",
        episode_id=ep_id,
        rgb=rgbs,
        K=np.tile(K, (T_out, 1, 1)),
        w2c=np.linalg.inv(poses),
        actions=pose_actions(poses),
        action_spec=ActionSpec(["yaw", "pitch"], [len(YAW_EDGES) + 1, len(PITCH_EDGES) + 1]),
        voxel_size=cfg.get("voxel_size", 1.0),
        grid_dims=tuple(cfg.get("grid_dims", (48, 48, 48))),
        depth=depth,
        meta={
            "sequence": seq,
            "recorded_frames": [start, start + real_len - 1],
            "inserts": ins,
            "recorded": [i for i, r in enumerate(recorded[:T_out]) if r],
            "synth_coverage_mean": float(
                np.mean(
                    [c for c, r in zip(cover[:T_out], recorded[:T_out], strict=True) if not r]
                    or [1.0]
                )
            ),
            "path_length_m": float(steps.sum()),
            "m_per_frame": float(steps.mean()),
        },
    )


def _one(args):
    cfg, raw, seq, start, ep_id, out_dir = args
    if not (Path(out_dir) / f"{ep_id}.npz").exists():
        save_npz(build_episode(cfg, raw, seq, start, ep_id), Path(out_dir))
    return ep_id


def collect(cfg: dict, out_dir: Path, split: str, n: int, seed: int) -> None:
    del seed  # deterministic: windows are fixed by the split ranges
    from multiprocessing import get_context

    splits = cfg.get("splits", DEFAULT_SPLITS)
    ins = cfg.get("inserts", 5)
    real_len = math.ceil((cfg.get("episode_len", 400) - 1) / (ins + 1)) + 1
    jobs = [
        (cfg, cfg["raw"], seq, s, f"gta_{split}_{seq}_{s:05d}", str(out_dir))
        for seq, s in windows(splits, split, n, real_len)
    ]
    workers = int(cfg.get("workers", max(1, (os.cpu_count() or 2) - 1)))
    with get_context("spawn").Pool(workers) as pool:
        for ep in pool.imap_unordered(_one, jobs):
            print(f"[gta] {split}: {ep}", flush=True)
