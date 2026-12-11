"""Per-pixel semantic class ids for label building.

Sources:
- `gt`   : environment-native semantics (traj.semantics, already in LabelClasses space).
- `dino` : DINOv2 patch features quantised with a k-means codebook into K pseudo-classes, so
           PERSIST's class-id voxel VAE stays architecturally unchanged.
- `none` : no semantics; every observed surface is OCC_UNLABELED (geometry-only ablation).
"""

from __future__ import annotations

import numpy as np

from w3d.schema import LabelClasses, Trajectory


class DinoFeaturizer:
    def __init__(self, model: str = "dinov2_vitb14", resolution: int = 224, device: str = "cuda"):
        import torch

        # Weights must be pre-fetched into $TORCH_HOME on the login node (compute nodes are offline).
        self.torch = torch
        self.model = torch.hub.load("facebookresearch/dinov2", model).to(device).eval()
        self.res = resolution - resolution % 14
        self.device = device

    def __call__(self, rgb: np.ndarray, batch: int = 32) -> np.ndarray:
        """(T, H, W, 3) uint8 -> (T, h, w, C) float32 L2-normalised patch features."""
        torch = self.torch
        F = torch.nn.functional
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        out = []
        for i in range(0, len(rgb), batch):
            x = (
                torch.from_numpy(rgb[i : i + batch]).to(self.device).permute(0, 3, 1, 2).float()
                / 255
            )
            x = F.interpolate(x, size=(self.res, self.res), mode="bilinear", align_corners=False)
            x = (x - mean) / std
            with torch.inference_mode():
                tok = self.model.forward_features(x)["x_norm_patchtokens"]
            g = self.res // 14
            f = F.normalize(tok, dim=-1).reshape(len(x), g, g, -1)
            out.append(f.float().cpu().numpy())
        return np.concatenate(out)


def fit_codebook(features: list[np.ndarray], k: int, seed: int = 0, max_samples: int = 500_000):
    from sklearn.cluster import MiniBatchKMeans

    X = np.concatenate([f.reshape(-1, f.shape[-1]) for f in features])
    rng = np.random.default_rng(seed)
    if len(X) > max_samples:
        X = X[rng.choice(len(X), max_samples, replace=False)]
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=8192, n_init=3).fit(X)
    return km.cluster_centers_.astype(np.float32)


def assign(features: np.ndarray, codebook: np.ndarray, out_hw) -> np.ndarray:
    """Nearest-centroid ids upsampled (nearest) to `out_hw`, in LabelClasses space."""
    T, h, w, C = features.shape
    ids = np.argmax(features.reshape(-1, C) @ codebook.T, axis=1).reshape(T, h, w)
    H, W = out_hw
    yi = np.minimum((np.arange(H) + 0.5) * h / H, h - 1).astype(int)
    xi = np.minimum((np.arange(W) + 0.5) * w / W, w - 1).astype(int)
    return LabelClasses.semantic(ids[:, yi][:, :, xi])


def pixel_semantics(traj: Trajectory, source: str, out_hw, featurizer=None, codebook=None):
    """Return (T, *out_hw) LabelClasses ids, or None for `none`."""
    if source == "none":
        return None
    if source == "gt":
        assert traj.semantics is not None, f"{traj.env} provides no GT semantics"
        s = traj.semantics
        H, W = s.shape[1:]
        yi = np.minimum((np.arange(out_hw[0]) + 0.5) * H / out_hw[0], H - 1).astype(int)
        xi = np.minimum((np.arange(out_hw[1]) + 0.5) * W / out_hw[1], W - 1).astype(int)
        s = s[:, yi][:, :, xi]
        return np.where(s >= 0, s, LabelClasses.OCC_UNLABELED).astype(np.int16)
    if source == "dino":
        assert featurizer is not None and codebook is not None
        return assign(featurizer(traj.rgb), codebook, out_hw)
    raise ValueError(f"unknown semantics source {source!r}")
