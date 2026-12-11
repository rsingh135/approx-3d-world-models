"""CARLA ground alignment: the road must fill one voxel layer just under a lattice boundary."""

import numpy as np

from w3d.envs.carla import ground_shift, road_height
from w3d.geometry import to_lattice


def _flat_road_view(cam_height=1.6, H=90, W=160, f=80.0):
    """A level camera looking along +x over a flat road at z = 0 (lower half: road, tag 1)."""
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    c2w = np.eye(4)
    c2w[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)  # cv cam: z fwd = world x
    c2w[2, 3] = cam_height
    v = np.arange(H)[:, None] + 0.5
    depth = np.where(v > H / 2, cam_height * f / np.maximum(v - H / 2, 1e-6), 0.0) * np.ones((1, W))
    depth[depth > 80] = 0
    tags = np.where(depth > 0, 1, 0)
    return depth.astype(np.float32), K, c2w, tags


def test_road_height_flat():
    depth, K, c2w, tags = _flat_road_view()
    assert abs(road_height(depth, K, c2w, tags)) < 1e-3


def test_road_height_none_without_road():
    depth, K, c2w, tags = _flat_road_view()
    assert road_height(depth, K, c2w, np.zeros_like(tags)) is None


def test_shift_puts_road_and_curb_in_one_layer():
    dz = ground_shift(0.0, 0.0, 0.2)
    road = to_lattice(np.array([[0, 0, 0.0 + dz]]), 1.0)[0, 2]
    curb = to_lattice(np.array([[0, 0, 0.153 + dz]]), 1.0)[0, 2]
    assert road == curb == -1  # layer [-1, 0): its top (z = 0) is 0.2 m above the shifted road
    # without the shift the road sits exactly on the boundary and floors into the layer above
    assert to_lattice(np.array([[0, 0, 1e-4]]), 1.0)[0, 2] == 0


def test_shift_falls_back_to_vehicle_height():
    assert ground_shift(None, 3.0, 0.2) == -3.2
