"""World-model rollout metrics: frame fidelity, revisit memory-decay, geometric consistency."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255.0**2 / max(mse, 1e-10)))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Gaussian-window SSIM (Wang et al. 2004) on uint8 RGB, averaged over channels."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    vals = []
    for c in range(a.shape[-1]):
        x, y = a[..., c], b[..., c]
        mx, my = gaussian_filter(x, 1.5), gaussian_filter(y, 1.5)
        sxx = gaussian_filter(x * x, 1.5) - mx**2
        syy = gaussian_filter(y * y, 1.5) - my**2
        sxy = gaussian_filter(x * y, 1.5) - mx * my
        m = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx**2 + my**2 + C1) * (sxx + syy + C2))
        vals.append(m.mean())
    return float(np.mean(vals))


class LPIPS:
    def __init__(self, device: str = "cuda"):
        import lpips
        import torch

        self.torch = torch
        self.fn = lpips.LPIPS(net="alex").to(device).eval()
        self.device = device

    def __call__(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """(N, H, W, 3) uint8 pairs -> (N,) distances."""
        t = self.torch

        def prep(x):
            return t.from_numpy(x).to(self.device).permute(0, 3, 1, 2).float() / 127.5 - 1

        with t.inference_mode():
            return self.fn(prep(a), prep(b)).flatten().cpu().numpy()


def find_revisits(w2c: np.ndarray, radius: float, max_angle_deg: float, min_gap: int):
    """(t_return, t_ref, gap) where frame t_return views the same place as an earlier t_ref.

    t_ref is the most recent earlier frame within `radius` and `max_angle_deg` that is at least
    `min_gap` steps back AND separated from t_return by an excursion (some frame in between was
    outside the radius). `gap` = steps since the place was last observed.
    """
    C = -np.einsum("tji,tj->ti", w2c[:, :3, :3], w2c[:, :3, 3])
    fwd = w2c[:, 2, :3]
    out = []
    for t in range(len(C)):
        d = np.linalg.norm(C[:t] - C[t], axis=-1)
        ang = np.degrees(np.arccos(np.clip(fwd[:t] @ fwd[t], -1, 1)))
        near = (d < radius) & (ang < max_angle_deg)
        cand = np.flatnonzero(near[: max(t - min_gap + 1, 0)])
        if len(cand) == 0:
            continue
        ref = int(cand[-1])
        if (np.linalg.norm(C[ref + 1 : t] - C[t], axis=-1) >= radius).any():
            out.append((t, ref, t - ref))
    return out


def memory_decay(
    pred: np.ndarray, gt: np.ndarray, revisits, bins=(0, 16, 32, 64, 128, 256, 1e9), lpips_fn=None
) -> list[dict]:
    """Metrics at revisit frames, binned by steps since last observed.

    Two comparisons per revisit (proposal Sec. Evaluation):
    - vs GT frame at t_return (accuracy)
    - vs the model's own earlier frame at t_ref (self-consistency / memory)
    """
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        sel = [r for r in revisits if lo <= r[2] < hi]
        if not sel:
            continue
        tr = np.array([r[0] for r in sel])
        tf = np.array([r[1] for r in sel])
        row = {
            "gap_lo": lo,
            "gap_hi": hi,
            "n": len(sel),
            "psnr_gt": float(np.mean([psnr(pred[a], gt[a]) for a in tr])),
            "ssim_gt": float(np.mean([ssim(pred[a], gt[a]) for a in tr])),
            "psnr_self": float(
                np.mean([psnr(pred[a], pred[b]) for a, b in zip(tr, tf, strict=True)])
            ),
        }
        if lpips_fn is not None:
            row["lpips_gt"] = float(lpips_fn(pred[tr], gt[tr]).mean())
            row["lpips_self"] = float(lpips_fn(pred[tr], pred[tf]).mean())
        rows.append(row)
    return rows


def frame_fidelity(pred: np.ndarray, gt: np.ndarray, horizons=(16, 64, 256), lpips_fn=None) -> dict:
    out = {}
    for h in horizons:
        if h > len(pred):
            continue
        out[f"psnr@{h}"] = float(np.mean([psnr(pred[i], gt[i]) for i in range(h)]))
        out[f"ssim@{h}"] = float(np.mean([ssim(pred[i], gt[i]) for i in range(h)]))
        if lpips_fn is not None:
            out[f"lpips@{h}"] = float(lpips_fn(pred[:h], gt[:h]).mean())
    return out


def retained_fraction(variant: float, baseline: float, no3d: float) -> float:
    """Share of the 3D-state gain retained: (variant - no3d) / (baseline - no3d).

    Use with a higher-is-better metric; `no3d` is a pixel-history baseline at equal compute.
    """
    denom = baseline - no3d
    return float("nan") if abs(denom) < 1e-12 else (variant - no3d) / denom
