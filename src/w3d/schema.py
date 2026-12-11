"""Common trajectory schema every environment adapter emits.

Conventions (enforced by `Trajectory.validate`):
- Camera: OpenCV (x right, y down, z forward). `w2c` maps world -> camera, shape (T, 4, 4).
- `K` intrinsics at the resolution of `rgb`, shape (T, 3, 3).
- `depth` is z-depth in world units (metres, or Luanti nodes), 0 = invalid.
- GT 3D is a per-timestep local grid aligned to the global lattice `floor(p / voxel_size)`:
  `gt_grid[t]` covers lattice indices `gt_grid_origin[t] + [0, dims)`.
- Grid class ids follow `LabelClasses` (FREE / UNKNOWN / OCC_UNLABELED / semantic 3+).
- `actions` is multi-discrete (T, A) int64; `action_spec` names each column and its cardinality.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class LabelClasses:
    FREE = 0
    UNKNOWN = 1
    OCC_UNLABELED = 2
    FIRST_SEMANTIC = 3

    @staticmethod
    def semantic(ids: np.ndarray) -> np.ndarray:
        return ids.astype(np.int16) + LabelClasses.FIRST_SEMANTIC

    @staticmethod
    def num_classes(num_semantic: int) -> int:
        return LabelClasses.FIRST_SEMANTIC + num_semantic


@dataclass
class ActionSpec:
    names: list[str]
    cardinalities: list[int]


@dataclass
class Trajectory:
    env: str
    episode_id: str
    rgb: np.ndarray  # (T, H, W, 3) uint8
    K: np.ndarray  # (T, 3, 3) float64
    w2c: np.ndarray  # (T, 4, 4) float64
    actions: np.ndarray  # (T, A) int64
    action_spec: ActionSpec
    voxel_size: float
    grid_dims: tuple[int, int, int]
    depth: np.ndarray | None = None  # (T, H, W) float32
    semantics: np.ndarray | None = None  # (T, H, W) int, GT per-pixel semantic id (env-native)
    gt_grid: np.ndarray | None = None  # (T, X, Y, Z) int16 in LabelClasses space
    gt_grid_origin: np.ndarray | None = None  # (T, 3) int64 lattice index of grid corner
    num_gt_semantic: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def T(self) -> int:
        return int(self.rgb.shape[0])

    def cam_centers(self) -> np.ndarray:
        """Camera centres in world coordinates, (T, 3)."""
        R = self.w2c[:, :3, :3]
        t = self.w2c[:, :3, 3]
        return -np.einsum("tji,tj->ti", R, t)

    def validate(self) -> None:
        T = self.T
        assert self.rgb.ndim == 4 and self.rgb.shape[-1] == 3 and self.rgb.dtype == np.uint8
        assert self.K.shape == (T, 3, 3), self.K.shape
        assert self.w2c.shape == (T, 4, 4), self.w2c.shape
        assert np.allclose(self.w2c[:, 3], [0, 0, 0, 1]), "w2c last row must be [0,0,0,1]"
        R = self.w2c[:, :3, :3]
        assert np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-4), (
            "w2c rotation not orthonormal"
        )
        assert self.actions.ndim == 2 and self.actions.shape[0] == T
        assert self.actions.shape[1] == len(self.action_spec.names)
        card = np.asarray(self.action_spec.cardinalities)
        assert (self.actions >= 0).all() and (self.actions < card).all(), "action out of range"
        assert self.voxel_size > 0 and len(self.grid_dims) == 3
        H, W = self.rgb.shape[1:3]
        if self.depth is not None:
            assert self.depth.shape == (T, H, W), self.depth.shape
            assert np.isfinite(self.depth).all() and (self.depth >= 0).all()
        if self.semantics is not None:
            assert self.semantics.shape == (T, H, W)
        if self.gt_grid is not None:
            assert self.gt_grid.shape == (T, *self.grid_dims), self.gt_grid.shape
            assert self.gt_grid_origin is not None and self.gt_grid_origin.shape == (T, 3)


def grid_origin_for(centers: np.ndarray, voxel_size: float, dims) -> np.ndarray:
    """Lattice index of the grid corner so that the grid is centred on `centers` (T, 3)."""
    dims = np.asarray(dims, dtype=np.int64)
    return np.floor(centers / voxel_size).astype(np.int64) - dims // 2
