"""GTA (TeFS) loader: pose and depth conventions, re-rendering, split windows."""

import math

import numpy as np
import pytest

pytest.importorskip("scipy")
from w3d.envs import gta as G  # noqa: E402

# Two real City01_Day metadata lines (frames 120 and 1201): straight ahead, and mid-turn.
META = [
    "fov：59 car position: 409.314 -767.4801 29.06042 cam0 position: 409.0955 -766.8816 30.0738 "
    "cam0 rotation: 0.07548346 2.956218 0.04104548 cam0 direction: -0.0007163781 0.9999989 "
    "0.001317434 cam1 position: 409.6347 -766.8812 30.04596 cam1 rotation: 0.07548346 2.956218 "
    "0.04104548 cam1 direction: -0.0007163781 0.9999989 0.001317434 world Time: 7 7 36 ExtraSunny",
    "fov：59 car position: 398.4018 -865.66 29.10091 cam0 position: 399.0569 -865.7209 30.10094 "
    "cam0 rotation: -0.4198243 0.9755945 -117.9248 cam0 direction: 0.8835393 -0.4682997 "
    "-0.007327251 cam1 position: 398.8039 -866.198 30.09175 cam1 rotation: -0.4198243 0.9755945 "
    "-117.9248 cam1 direction: 0.8835393 -0.4682997 -0.007327251 world Time: 8 0 43 ExtraSunny",
]


def _cam1(line):
    import re

    return np.array(
        [float(x) for x in re.search(r"cam1 position:\s*(\S+) (\S+) (\S+)", line).groups()]
    )


@pytest.mark.parametrize("line", META)
def test_pose_matches_logged_direction_and_stereo_baseline(line):
    m = G.parse_meta(line)
    T = G.c2w_from_meta(m)
    R = T[:3, :3]
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-9)
    assert np.linalg.det(R) == pytest.approx(1.0)
    # OpenCV z (forward) is the logged view direction
    np.testing.assert_allclose(R[:, 2], m["dir"] / np.linalg.norm(m["dir"]), atol=3e-4)
    # the right camera sits 0.54 m along OpenCV +x (right): checks yaw, pitch and roll together
    off = np.linalg.inv(T) @ np.r_[_cam1(line), 1.0]
    np.testing.assert_allclose(off[:3], [0.54, 0, 0], atol=0.01)


def test_ndc_to_z_inverts_the_projection():
    # forward model: NDC of a point at z-depth z on pixel (j, i), per processDepth.py's inverse
    nrl = G._near_ray_len()
    j, i = 700, 1500
    for z in (2.0, 15.0, 120.0):
        ray = z * nrl[j, i] / G.NEAR
        ndc = nrl[j, i] / ray - G.NEAR / (2 * G.FAR) * nrl[j, i]
        img = np.zeros((G.H_SRC, G.W_SRC), np.float32)
        img[j, i] = ndc
        assert G.ndc_to_z(img)[j, i] == pytest.approx(z, rel=1e-4)
    assert (
        G.ndc_to_z(np.zeros((G.H_SRC, G.W_SRC), np.float32))[0, 0] > 1e4
    )  # sky: far beyond max_depth


def test_intrinsics_scale_with_box_downsampling():
    K = G.intrinsics(360, 640)
    assert K[0, 0] == pytest.approx(320) and K[1, 1] == pytest.approx(320)
    assert (K[0, 2], K[1, 2]) == pytest.approx((319.5 + 1 / 6, 179.5 + 1 / 6))
    assert 2 * math.degrees(math.atan(320 / K[0, 0])) == pytest.approx(90)


def test_render_at_source_pose_reproduces_source():
    rng = np.random.default_rng(0)
    H, W = 36, 64
    K = G.intrinsics(H, W)
    rgb = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    z = np.full((H, W), 10.0, np.float32)
    T = G.c2w_from_meta(G.parse_meta(META[1]))
    out, zt, seen = G.render(K, T, [(rgb, z, T, 1.0)])
    assert seen.all()
    np.testing.assert_array_equal(out, rgb)
    np.testing.assert_allclose(zt, 10.0, rtol=1e-6)


def test_render_moves_content_the_right_way():
    # a camera 1 m closer to a fronto-parallel wall sees its centre texel bigger, not shifted
    H, W = 90, 160
    K = np.array([[80.0, 0, 79.5], [0, 80.0, 44.5], [0, 0, 1]])
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[40:50, 75:85] = 255
    z = np.full((H, W), 10.0, np.float32)
    T0 = np.eye(4)
    T1 = np.eye(4)
    T1[2, 3] = 5.0  # 5 m forward along OpenCV z
    out, _, _ = G.render(K, T1, [(rgb, z, T0, 1.0)])
    white = np.argwhere(out[..., 0] > 128)
    assert white[:, 0].mean() == pytest.approx(44.5, abs=1) and white[:, 1].mean() == pytest.approx(
        79.5, abs=1
    )
    assert len(white) > 3 * 100  # 2x magnification -> ~4x area


def test_windows_disjoint_and_spread():
    real_len = 68
    tr = G.windows(G.DEFAULT_SPLITS, "train", 48, real_len)
    va = G.windows(G.DEFAULT_SPLITS, "val", 8, real_len)
    te = G.windows(G.DEFAULT_SPLITS, "test", 12, real_len)
    assert not set(tr) & set(va)
    assert {s for s, _ in te} == {"City02_Day"} and {s for s, _ in tr} == {
        "City01_Day",
        "City01_Night",
    }
    for ws in (tr, va, te):
        by = {}
        for seq, s in ws:
            by.setdefault(seq, []).append(s)
        for starts in by.values():
            assert np.all(np.diff(sorted(starts)) >= real_len)
    with pytest.raises(ValueError):
        G.windows(G.DEFAULT_SPLITS, "test", 100, real_len)


def test_pose_actions_bins_turns():
    T = np.tile(np.eye(4), (5, 1, 1))
    from scipy.spatial.transform import Rotation

    for t in range(5):  # yaw about world z by 0.3 deg per frame (left turn)
        T[t, :3, :3] = Rotation.from_euler("z", 0.3 * t, degrees=True).as_matrix() @ np.array(
            [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        )
    a = G.pose_actions(T)
    assert a.shape == (5, 2)
    assert (a[:, 0] == np.digitize(0.3, G.YAW_EDGES)).all() and (a[:, 1] == 1).all()
