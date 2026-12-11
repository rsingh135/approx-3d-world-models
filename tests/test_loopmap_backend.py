import numpy as np

from w3d.labels import estimators


def test_loopmap_registered():
    assert estimators.BACKENDS["loopmap"] is estimators.loopmap


def test_loopmap_to_dp_inverts_camera_to_world():
    rng = np.random.default_rng(0)
    T = 3
    c2w = np.tile(np.eye(4), (T, 1, 1))
    for i in range(T):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        c2w[i, :3, :3] = q * np.sign(np.linalg.det(q))
        c2w[i, :3, 3] = rng.normal(size=3)
    K = np.tile(np.diag([100.0, 100.0, 1.0]), (T, 1, 1))
    depth = rng.uniform(1, 5, (T, 4, 6)).astype(np.float32)
    dp = estimators._loopmap_to_dp(c2w, K, depth)
    np.testing.assert_allclose(dp.w2c @ c2w, np.tile(np.eye(4), (T, 1, 1)), atol=1e-10)
    assert dp.depth.dtype == np.float32 and dp.depth.shape == (T, 4, 6)
    assert dp.conf is None  # LoopMap has no confidence output: conf_drop must not be used with it


def test_local_or_download_prefers_matching_prefetched_file(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(estimators, "_gated_download", lambda r, f: calls.append((r, f)) or "dl")
    good = tmp_path / "vggt_omega_1b_512.pt"
    good.write_bytes(b"x")
    assert estimators._local_or_download(str(good), "repo", "vggt_omega_1b_512.pt") == str(good)
    assert calls == []
    # missing file (the AWS failure: cluster_env exported a path setup never downloaded)
    missing = tmp_path / "nope" / "vggt_omega_1b_512.pt"
    assert estimators._local_or_download(str(missing), "repo", "vggt_omega_1b_512.pt") == "dl"
    # a prefetched file for a different checkpoint must not be loaded in place of `filename`
    other = tmp_path / "vggt_omega_1b_416_reproduce.pt"
    other.write_bytes(b"x")
    assert estimators._local_or_download(str(other), "repo", "vggt_omega_1b_512.pt") == "dl"
    assert estimators._local_or_download("", "repo", "vggt_omega_1b_512.pt") == "dl"


def test_sky_mask_drops_far_pixels_at_target_resolution(monkeypatch):
    T = 2
    w2c = np.tile(np.eye(4), (T, 1, 1))
    ref_depth = np.full((T, 4, 8), 10.0, np.float32)
    ref_depth[:, :2] = 95.0  # top half is sky for the reference estimator
    ref = estimators.DepthPose(ref_depth, np.tile(np.eye(3), (T, 1, 1)), w2c, None)
    monkeypatch.setattr(estimators, "estimate", lambda traj, backend, **kw: ref)
    monkeypatch.setattr(estimators, "sim3_align_to_gt", lambda dp, traj: dp)
    dp = estimators.DepthPose(np.full((T, 2, 4), 13.0, np.float32), ref.K, w2c, None)
    out = estimators.sky_mask(dp, traj=None, backend="da3", far=80.0)
    assert (out.depth[:, 0] == 0).all() and (out.depth[:, 1] == 13.0).all()
    assert out.depth.dtype == np.float32 and out.w2c is w2c
