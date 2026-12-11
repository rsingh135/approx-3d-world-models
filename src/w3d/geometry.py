"""Camera geometry, unprojection, lattice fusion and trajectory alignment (numpy, CPU)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from w3d.schema import LabelClasses


def pixel_grid(H: int, W: int, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    v, u = np.mgrid[stride // 2 : H : stride, stride // 2 : W : stride]
    return u.astype(np.float64) + 0.5, v.astype(np.float64) + 0.5


def unproject(depth: np.ndarray, K: np.ndarray, w2c: np.ndarray, stride: int = 1):
    """Back-project one depth map to world points.

    Returns (points (N,3), cam_center (3,), pixel_index (N,) into the strided pixel grid).
    """
    H, W = depth.shape
    u, v = pixel_grid(H, W, stride)
    d = depth[v.astype(int), u.astype(int)]
    valid = d > 0
    x = (u - K[0, 2]) / K[0, 0] * d
    y = (v - K[1, 2]) / K[1, 1] * d
    pc = np.stack([x, y, d], -1)[valid]
    c2w = np.linalg.inv(w2c)
    pw = pc @ c2w[:3, :3].T + c2w[:3, 3]
    return pw, c2w[:3, 3], np.flatnonzero(valid.ravel())


def to_lattice(points: np.ndarray, voxel_size: float) -> np.ndarray:
    return np.floor(points / voxel_size).astype(np.int64)


_PACK_OFF = 1 << 20  # lattice coordinates must satisfy |c| < 2**20
_PACK_MUL = 1 << 21


def pack_keys(keys: np.ndarray) -> np.ndarray:
    """(N, 3) int64 lattice indices -> (N,) int64 keys (1-D np.unique is far faster than axis=0)."""
    k = keys + _PACK_OFF
    return (k[:, 0] * _PACK_MUL + k[:, 1]) * _PACK_MUL + k[:, 2]


def unpack_keys(p: np.ndarray) -> np.ndarray:
    z = p % _PACK_MUL
    p = p // _PACK_MUL
    y = p % _PACK_MUL
    x = p // _PACK_MUL
    return np.stack([x, y, z], 1) - _PACK_OFF


def free_space_samples(
    points: np.ndarray, center: np.ndarray, voxel_size: float, max_samples: int = 64
) -> np.ndarray:
    """Points sampled along each camera->surface ray, strictly in front of the surface voxel."""
    if len(points) == 0:
        return np.zeros((0, 3))
    ray = points - center
    dist = np.linalg.norm(ray, axis=-1)
    n = np.clip((dist / voxel_size).astype(int), 1, max_samples)
    # fractions in (0, 1 - 1/n): stop one voxel short of the surface
    k = np.arange(max_samples)[None, :]
    frac = (k + 0.5) / n[:, None]
    stop = 1.0 - 1.0 / np.maximum(n[:, None], 1)
    keep = (k < n[:, None]) & (frac < stop)
    samples = center[None, None, :] + frac[..., None] * ray[:, None, :]
    return samples[keep]


@dataclass
class FrameObs:
    """Per-frame lattice observations, precomputed once per trajectory."""

    occ_keys: np.ndarray  # (N, 3) int64 lattice indices of observed surfaces
    occ_sem: np.ndarray  # (N,) int16 class id in LabelClasses space
    free_keys: np.ndarray  # (M, 3) int64


def observe_frame(depth, K, w2c, sem_pixels, voxel_size, stride=2, carve=True) -> FrameObs:
    """Turn one depth map (+ optional per-pixel semantic class ids) into lattice observations."""
    pw, center, pix = unproject(depth, K, w2c, stride)
    occ = to_lattice(pw, voxel_size)
    if sem_pixels is None:
        sem = np.full(len(occ), LabelClasses.OCC_UNLABELED, np.int16)
    else:
        H, W = depth.shape
        u, v = pixel_grid(H, W, stride)
        sem = sem_pixels[v.astype(int), u.astype(int)].ravel()[pix].astype(np.int16)
    free = (
        unpack_keys(
            np.unique(pack_keys(to_lattice(free_space_samples(pw, center, voxel_size), voxel_size)))
        )
        if carve
        else np.zeros((0, 3), np.int64)
    )
    return FrameObs(occ, sem, free)


def fuse_to_grid(frames: list[FrameObs], origin: np.ndarray, dims) -> np.ndarray:
    """Fuse lattice observations into one local grid (X, Y, Z) int16.

    Priority: occupied (majority semantic vote) > free > unknown.
    """
    dims = np.asarray(dims)
    grid = np.full(tuple(dims), LabelClasses.UNKNOWN, np.int16)
    if not frames:
        return grid

    def local(keys):
        idx = keys - origin
        ok = ((idx >= 0) & (idx < dims)).all(1)
        return idx[ok], ok

    free = np.concatenate([f.free_keys for f in frames])
    fi, _ = local(free)
    grid[fi[:, 0], fi[:, 1], fi[:, 2]] = LabelClasses.FREE

    occ = np.concatenate([f.occ_keys for f in frames])
    sem = np.concatenate([f.occ_sem for f in frames])
    oi, ok = local(occ)
    sem = sem[ok]
    if len(oi):
        flat = np.ravel_multi_index(oi.T, tuple(dims))
        # majority vote per voxel: sort by (voxel, class), count runs, take argmax per voxel
        order = np.lexsort((sem, flat))
        flat, sem = flat[order], sem[order]
        pair = flat.astype(np.int64) * 65536 + sem.astype(np.int64)
        uniq, counts = np.unique(pair, return_counts=True)
        vox = uniq // 65536
        cls = (uniq % 65536).astype(np.int16)
        # prefer labelled classes over OCC_UNLABELED on ties by a tiny bonus
        score = counts * 2 + (cls != LabelClasses.OCC_UNLABELED)
        best = np.lexsort((score, vox))
        last = np.r_[vox[best][1:] != vox[best][:-1], True]
        grid.ravel()[vox[best][last]] = cls[best][last]
    return grid


class GridAccumulator:
    """Incremental version of `fuse_to_grid` over a fixed world bounding box.

    `add` folds one frame in; `crop(origin)` returns the local grid with exactly the result
    `fuse_to_grid(frames_added_so_far, origin, dims)` would give (same priority and tie-breaks),
    without re-fusing the whole prefix for every timestep.
    """

    def __init__(self, lo: np.ndarray, ext: np.ndarray, dims):
        self.lo = np.asarray(lo, np.int64)
        self.ext = np.asarray(ext, np.int64)
        self.dims = np.asarray(dims, np.int64)
        self.free = np.zeros(tuple(self.ext), bool)
        self.best_cls = np.full(tuple(self.ext), LabelClasses.UNKNOWN, np.int16)
        self.best_score = np.zeros(tuple(self.ext), np.int32)
        self.counts: dict[int, int] = {}

    def _inb(self, keys):
        idx = keys - self.lo
        ok = ((idx >= 0) & (idx < self.ext)).all(1)
        return idx[ok], ok

    def add(self, f: FrameObs) -> None:
        fi, _ = self._inb(f.free_keys)
        self.free[fi[:, 0], fi[:, 1], fi[:, 2]] = True
        oi, ok = self._inb(f.occ_keys)
        if not len(oi):
            return
        flat = np.ravel_multi_index(oi.T, tuple(self.ext)).astype(np.int64)
        pair = flat * 65536 + f.occ_sem[ok].astype(np.int64)
        uniq, c = np.unique(pair, return_counts=True)
        keys = uniq.tolist()
        cnt = np.fromiter((self.counts.get(k, 0) for k in keys), np.int64, len(keys)) + c
        # no strict= : collect runs under python3.8 inside carla.sif
        self.counts.update(zip(keys, cnt.tolist()))  # noqa: B905
        vox = uniq // 65536
        cls = (uniq % 65536).astype(np.int16)
        score = (cnt * 2 + (cls != LabelClasses.OCC_UNLABELED)).astype(np.int32)
        # per touched voxel, the best (score, class) among its touched pairs
        order = np.lexsort((cls, score, vox))
        vox, cls, score = vox[order], cls[order], score[order]
        last = np.r_[vox[1:] != vox[:-1], True]
        vox, cls, score = vox[last], cls[last], score[last]
        bs, bc = self.best_score.ravel(), self.best_cls.ravel()
        cur_s, cur_c = bs[vox], bc[vox]
        upd = (score > cur_s) | ((score == cur_s) & (cls > cur_c))
        bs[vox[upd]] = score[upd]
        bc[vox[upd]] = cls[upd]

    def crop(self, origin: np.ndarray) -> np.ndarray:
        o = np.asarray(origin, np.int64) - self.lo
        sl = tuple(slice(int(o[i]), int(o[i] + self.dims[i])) for i in range(3))
        grid = np.full(tuple(self.dims), LabelClasses.UNKNOWN, np.int16)
        grid[self.free[sl]] = LabelClasses.FREE
        bc = self.best_cls[sl]
        m = bc != LabelClasses.UNKNOWN
        grid[m] = bc[m]
        return grid


def fuse_sequence(
    frames: list[FrameObs],
    origins: np.ndarray,
    dims,
    past: int | None = None,
    future: int | None = 0,
    max_voxels: int = 400_000_000,
) -> np.ndarray:
    """labels[t] = fuse_to_grid(frames[lo_t:hi_t], origins[t], dims) for every t.

    Cumulative (`past=None, future=0`) and whole-trajectory (`past=None, future=None`) windows
    are computed incrementally in one pass; other windows fall back to per-step fusion.
    """
    origins = np.asarray(origins, np.int64)
    dims = np.asarray(dims, np.int64)
    T = len(origins)
    if future is not None:
        assert len(frames) == T, "windowed fusion needs one observation per timestep"
    lo = origins.min(0)
    ext = (origins + dims).max(0) - lo
    incremental = past is None and future in (0, None) and np.prod(ext) <= max_voxels
    out = np.empty((T, *dims), np.int16)
    if not incremental:
        for t in range(T):
            a = 0 if past is None else max(0, t - past)
            b = len(frames) if future is None else min(T, t + future + 1)
            out[t] = fuse_to_grid(frames[a:b], origins[t], dims)
        return out
    acc = GridAccumulator(lo, ext, dims)
    if future is None:
        for f in frames:
            acc.add(f)
        for t in range(T):
            out[t] = acc.crop(origins[t])
    else:
        for t in range(T):
            acc.add(frames[t])
            out[t] = acc.crop(origins[t])
    return out


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Least-squares Sim(3) s,R,t with dst ~= s * R @ src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    var = (xs**2).sum() / len(src)
    s = float(np.trace(np.diag(S) @ D) / var) if with_scale and var > 1e-12 else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def apply_sim3_to_w2c(w2c: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Re-express cameras in a new world frame x' = s R x + t (depth scales by s)."""
    c2w = np.linalg.inv(w2c)
    out = np.empty_like(c2w)
    out[:, :3, :3] = R @ c2w[:, :3, :3]
    out[:, :3, 3] = (s * (R @ c2w[:, :3, 3].T)).T + t
    out[:, 3] = [0, 0, 0, 1]
    return np.linalg.inv(out)


def rotation_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    Rrel = np.einsum("tij,tkj->tik", Ra, Rb)
    cos = (np.trace(Rrel, axis1=1, axis2=2) - 1) / 2
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def look_at_w2c(eye: np.ndarray, target: np.ndarray, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """OpenCV w2c for a camera at `eye` looking at `target` (world z-up)."""
    f = target - eye
    f = f / np.linalg.norm(f)
    r = np.cross(f, np.asarray(up, float))
    if np.linalg.norm(r) < 1e-8:
        r = np.cross(f, [0.0, 1.0, 0.0])
    r = r / np.linalg.norm(r)
    d = np.cross(f, r)  # image-down axis
    R = np.stack([r, d, f])  # rows: camera axes in world
    w2c = np.eye(4)
    w2c[:3, :3] = R
    w2c[:3, 3] = -R @ eye
    return w2c
