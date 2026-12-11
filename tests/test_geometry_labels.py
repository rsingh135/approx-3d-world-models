import numpy as np
import pytest

from w3d.envs import synthetic
from w3d.geometry import apply_sim3_to_w2c, umeyama
from w3d.label_eval.metrics import grid_metrics, pose_metrics
from w3d.labels import estimators, variants
from w3d.schema import LabelClasses as L


@pytest.fixture(scope="module")
def traj():
    t = synthetic.generate(seed=3, T=16, H=40, W=40)
    t.validate()
    return t


def test_v0_is_gt(traj):
    lab, origin, _, _ = variants.build(traj, "V0")
    m = grid_metrics(lab, origin, traj.gt_grid, traj.gt_grid_origin)
    assert m["occ_iou"] == pytest.approx(1.0)


def test_no3d_is_all_unknown(traj):
    """The matched-compute baseline: GT cameras and grid placement, every voxel UNKNOWN."""
    lab, origin, cams, dp = variants.build(traj, "no3d")
    assert lab.shape == traj.gt_grid.shape and lab.dtype == np.int16
    assert (lab == L.UNKNOWN).all()
    assert np.array_equal(origin, traj.gt_grid_origin)
    assert np.array_equal(cams["w2c"], traj.w2c) and dp is None
    with pytest.raises(ValueError):
        variants.resolve({"preset": "no3d", "semantics": "dino"})


def test_v2_gt_depth_round_trip(traj):
    """Fusing GT depth with GT pose must only mark GT-occupied voxels (surface precision)."""
    lab, origin, _, _ = variants.build(traj, {"preset": "V2", "semantics": "gt"})
    m = grid_metrics(lab, origin, traj.gt_grid, traj.gt_grid_origin)
    assert m["occ_precision"] > 0.97
    assert m["sem_acc_same_space"] > 0.95
    assert 0 < m["occ_recall"] < 1  # visible surfaces only


def test_free_space_carving_is_consistent(traj):
    lab, origin, _, _ = variants.build(traj, {"preset": "V2", "semantics": "none"})
    free = lab == L.FREE
    gt_occ = traj.gt_grid >= L.OCC_UNLABELED
    assert free.any()
    assert (free & gt_occ).sum() / free.sum() < 0.03  # carved space is (almost) never solid


def test_v1_complete_geometry(traj):
    lab, origin, _, _ = variants.build(traj, {"preset": "V1", "semantics": "gt"})
    m = grid_metrics(lab, origin, traj.gt_grid, traj.gt_grid_origin)
    assert m["occ_iou"] == pytest.approx(1.0)
    assert (lab >= L.FIRST_SEMANTIC).sum() < (traj.gt_grid >= L.FIRST_SEMANTIC).sum()


def test_noise_degrades_monotonically(traj):
    ious = []
    for s in (0.0, 0.05, 0.2):
        spec = {
            "preset": "V2",
            "semantics": "none",
            "depth": {"backend": "gt_noise", "depth_rel_std": s, "depth_frame_scale_std": s},
        }
        lab, origin, _, _ = variants.build(traj, spec)
        ious.append(grid_metrics(lab, origin, traj.gt_grid, traj.gt_grid_origin)["surf_precision"])
    assert ious[0] > ious[1] > ious[2]


def test_pose_noise_v4_path(traj):
    spec = {
        "preset": "V4",
        "semantics": "none",
        "depth": {
            "backend": "gt_noise",
            "depth_rel_std": 0.0,
            "depth_frame_scale_std": 0.0,
            "pose_trans_std": 0.05,
            "pose_rot_std_deg": 0.5,
        },
    }
    lab, origin, cams, dp = variants.build(traj, spec)
    assert lab.shape == traj.gt_grid.shape
    pm = pose_metrics(dp.w2c, traj.w2c)
    assert pm["pose_ate"] > 0


def test_umeyama_recovers_sim3():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 3))
    s, R = 2.5, np.linalg.qr(rng.normal(size=(3, 3)))[0]
    R *= np.sign(np.linalg.det(R))
    t = np.array([1.0, -2.0, 0.5])
    s2, R2, t2 = umeyama(x, s * x @ R.T + t)
    assert s2 == pytest.approx(s) and np.allclose(R2, R) and np.allclose(t2, t)


def test_pose_metrics_invariant_to_sim3(traj):
    s, R, t = 3.0, np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0], np.ones(3)
    R *= np.sign(np.linalg.det(R))
    moved = apply_sim3_to_w2c(traj.w2c, s, R, t)
    pm = pose_metrics(moved, traj.w2c)
    assert pm["pose_ate"] < 1e-6 and pm["pose_rot_err_deg"] < 1e-3


def test_pose_rot_err_stable_on_straight_path():
    """A straight drive leaves the centre alignment's roll free; orientations must still score ~0."""
    from w3d.geometry import look_at_w2c

    T = 64
    eyes = np.stack([np.linspace(0, 16, T), np.zeros(T), np.full(T, 1.5)], 1)
    gt = np.stack([look_at_w2c(e, e + [10.0, 0, 0]) for e in eyes])
    noisy = np.linalg.inv(gt)
    noisy[:, :3, 3] += np.random.default_rng(0).normal(scale=0.05, size=(T, 3))
    pm = pose_metrics(np.linalg.inv(noisy), gt)
    assert pm["pose_rot_err_deg"] < 0.1 and pm["pose_rpe_rot_deg"] < 1e-6


def test_chain_chunks_recovers_trajectory(traj):
    """Chunked predictions in per-chunk frames with per-chunk scale are stitched back exactly."""
    gt = estimators.gt(traj)
    ranges = estimators.chunk_ranges(traj.T, 6, 2)
    chunks = []
    for i, (s, e) in enumerate(ranges):
        sc = 1.0 + 0.3 * i
        c2w = np.linalg.inv(gt.w2c[s:e])
        c2w = np.linalg.inv(c2w[0])[None] @ c2w  # chunk frame: first camera = identity
        c2w[:, :3, 3] *= sc
        chunks.append(estimators.DepthPose(gt.depth[s:e] * sc, gt.K[s:e], np.linalg.inv(c2w)))
    out = estimators.chain_chunks(chunks, ranges, traj.T)
    pm = pose_metrics(out.w2c, traj.w2c)
    assert pm["pose_ate"] < 1e-6
    assert pm["pose_sim3_scale"] == pytest.approx(1.0)  # chained to chunk-0 scale (=GT here)


def test_fuse_sequence_matches_per_step_fusion():
    """Incremental fusion must reproduce fuse_to_grid on every window type, tie-breaks included."""
    from w3d.envs import synthetic
    from w3d.geometry import fuse_sequence, fuse_to_grid, observe_frame

    tr = synthetic.generate(seed=3, T=12, H=32, W=32)
    rng = np.random.default_rng(0)
    obs = []
    for t in range(tr.T):
        # noisy semantics so voxels receive conflicting votes
        sem = np.where(
            rng.random(tr.depth[t].shape) < 0.3,
            rng.integers(3, 6, tr.depth[t].shape),
            tr.semantics[t],
        )
        obs.append(
            observe_frame(
                tr.depth[t],
                tr.K[t],
                tr.w2c[t],
                sem.astype(np.int16),
                tr.voxel_size,
                stride=2,
                carve=True,
            )
        )
    # moving window origins exercise the crop
    origins = tr.gt_grid_origin + np.cumsum(rng.integers(-1, 2, (tr.T, 3)), 0)
    for past, future in ((None, 0), (None, None), (3, 0), (None, 2)):
        want = np.stack(
            [
                fuse_to_grid(
                    obs[
                        (0 if past is None else max(0, t - past)) : (
                            tr.T if future is None else min(tr.T, t + future + 1)
                        )
                    ],
                    origins[t],
                    tr.grid_dims,
                )
                for t in range(tr.T)
            ]
        )
        got = fuse_sequence(obs, origins, tr.grid_dims, past, future)
        assert np.array_equal(got, want), (past, future)


def test_raycast_depth_unprojects_into_hit_voxels():
    """Every rendered depth must floor into an occupied voxel: strays would accumulate under fusion."""
    from w3d.envs.synthetic import raycast
    from w3d.geometry import look_at_w2c, to_lattice, unproject

    rng = np.random.default_rng(5)
    vol = np.full((40, 40, 40), -1, np.int16)
    hx, hy = np.meshgrid(np.arange(40), np.arange(40), indexing="ij")
    h = (14 + 5 * np.sin(hx / 5.0) * np.cos(hy / 4.0)).astype(int)
    for i in range(40):
        for j in range(40):
            vol[i, j, : h[i, j]] = rng.integers(0, 4)
    H, W = 120, 160
    K = np.array([[100.0, 0, W / 2], [0, 100.0, H / 2], [0, 0, 1.0]])
    origin_idx = np.array([-7, 13, 2])  # world lattice = voxel index + origin_idx
    for k in range(6):
        eye = np.array([rng.uniform(5, 35), rng.uniform(5, 35), 0.0])
        eye[2] = h[int(eye[0]), int(eye[1])] + 1.6
        target = eye + np.array([np.cos(k), np.sin(k), -0.3]) * 5
        w2c = look_at_w2c(eye + origin_idx, target + origin_idx)
        depth, _ = raycast(vol, K, w2c, H, W, origin_idx=origin_idx, max_dist=80.0)
        pw, _, _ = unproject(depth, K, w2c, stride=1)
        v = to_lattice(pw, 1.0) - origin_idx
        assert ((v >= 0) & (v < 40)).all(1).all(), "a hit landed outside the volume"
        occ = vol[v[:, 0], v[:, 1], v[:, 2]] >= 0
        assert len(occ) > 1000
        assert occ.all(), (
            f"view {k}: {np.sum(~occ)} of {len(occ)} depth samples fall in free voxels"
        )


def test_raycast_camera_voxel_is_transparent():
    from w3d.envs.synthetic import raycast

    vol = np.full((10, 10, 10), -1, np.int16)
    vol[:, :, :3] = 2  # floor
    vol[5, 5, 3] = 7  # the "water" node the camera stands in
    K = np.array([[40.0, 0, 20], [0, 40.0, 15], [0, 0, 1.0]])
    from w3d.geometry import look_at_w2c

    eye = np.array([5.5, 5.5, 3.5])
    w2c = look_at_w2c(eye, eye + np.array([1.0, 0.2, -0.4]))
    depth, sem = raycast(vol, K, w2c, 30, 40)
    assert (depth[depth > 0] > 0.3).all(), "rays must not hit the camera's own voxel"
    assert (sem[depth > 0] == 2).all()


def test_path_scale_alignment():
    from w3d.labels.estimators import DepthPose, align_scale_to_gt_path, path_scale

    tr = synthetic.generate(seed=2, T=10, H=16, W=16)
    c2w = np.linalg.inv(tr.w2c)
    c2w[:, :3, 3] *= 0.25  # an estimate at a quarter of the true scale
    est = DepthPose(tr.depth * 0.25, tr.K, np.linalg.inv(c2w))
    assert abs(path_scale(est.w2c, tr.w2c) - 4.0) < 1e-6
    out = align_scale_to_gt_path(est, tr)
    assert np.allclose(out.depth, tr.depth, atol=1e-5)
    assert np.allclose(np.linalg.inv(out.w2c)[:, :3, 3], np.linalg.inv(tr.w2c)[:, :3, 3], atol=1e-6)


def test_path_scale_robust_to_discrete_steps_and_jitter():
    """GT moves in 0/0.25 jumps, the estimate is a smooth path at 1/3 scale plus jitter."""
    from w3d.geometry import look_at_w2c
    from w3d.labels.estimators import path_scale

    rng = np.random.default_rng(0)
    T = 120
    steps = np.where(rng.random(T - 1) < 0.3, 0.25, 0.0)
    xg = np.concatenate([[0.0], np.cumsum(steps)])
    cg = np.stack([xg, np.zeros(T), np.full(T, 1.6)], 1)
    ce = cg / 3.0 + rng.normal(0, 0.01, cg.shape)  # a third of the scale, 1 cm jitter
    gt = np.stack([look_at_w2c(c, c + np.array([1.0, 0, 0])) for c in cg])
    est = np.stack([look_at_w2c(c, c + np.array([1.0, 0, 0])) for c in ce])
    s = path_scale(est, gt)
    assert abs(s - 3.0) < 0.15, s


def test_oracle_depth_scale_removes_per_frame_scale_error(traj):
    """A badly per-frame-scaled estimate becomes near-exact once oracle scale is applied."""
    from w3d.label_eval.metrics import depth_metrics

    dp = estimators.gt_noise(traj, depth_rel_std=0.0, depth_frame_scale_std=0.5, seed=1)
    before = depth_metrics(dp.depth, traj.depth)["depth_absrel"]
    fixed = estimators.oracle_depth_scale(dp, traj)
    after = depth_metrics(fixed.depth, traj.depth)["depth_absrel"]
    assert before > 0.1
    assert after < 1e-4
    lab, origin, _, _ = variants.build(
        traj,
        {
            "preset": "V2",
            "semantics": "none",
            "scale_align": "oracle_depth",
            "depth": {"backend": "gt_noise", "depth_rel_std": 0.0, "depth_frame_scale_std": 0.5},
        },
    )
    m = grid_metrics(lab, origin, traj.gt_grid, traj.gt_grid_origin)
    assert m["occ_precision"] > 0.97


def test_gt_noise_realisation_differs_per_episode():
    a = synthetic.generate(seed=2, T=10, H=16, W=16)
    b = synthetic.generate(seed=2, T=10, H=16, W=16)
    b.episode_id = a.episode_id + "_other"
    da = estimators.gt_noise(a, depth_rel_std=0.0, depth_frame_scale_std=0.0, pose_rot_std_deg=1.0)
    db = estimators.gt_noise(b, depth_rel_std=0.0, depth_frame_scale_std=0.0, pose_rot_std_deg=1.0)
    assert not np.allclose(da.w2c, db.w2c)
    again = estimators.gt_noise(
        a, depth_rel_std=0.0, depth_frame_scale_std=0.0, pose_rot_std_deg=1.0
    )
    assert np.allclose(da.w2c, again.w2c)


def test_mask_depth_drops_low_confidence_and_far_side_of_steps():
    depth = np.full((1, 8, 8), 2.0, np.float32)
    depth[0, :, 4:] = 4.0  # one vertical depth step between columns 3 and 4
    conf = np.ones((1, 8, 8), np.float32)
    conf[0, 0, :] = 0.0  # the whole first row is low confidence
    dp = estimators.DepthPose(depth, np.eye(3), np.tile(np.eye(4), (1, 1, 1)), conf)
    m = estimators.mask_depth(dp, conf_drop=0.125)
    assert (m.depth[0, 0] == 0).all() and (m.depth[0, 1:] > 0).all()
    e = estimators.mask_depth(dp, edge_rel=0.5)
    assert (e.depth[0, :, 4] == 0).all(), "far side of the step is dropped"
    assert (e.depth[0, :, 3] == 2.0).all() and (e.depth[0, :, 5] == 4.0).all()


def test_sim3_align_recovers_gt_frame():
    from scipy.spatial.transform import Rotation

    tr = synthetic.generate(seed=4, T=12, H=16, W=16)
    gt = estimators.gt(tr)
    s, R, t = 0.4, Rotation.from_euler("xyz", [20, -35, 70], degrees=True).as_matrix(), [3, -2, 1]
    from w3d.geometry import apply_sim3_to_w2c

    gauged = estimators.DepthPose(gt.depth * s, gt.K, apply_sim3_to_w2c(gt.w2c, s, R, np.array(t)))
    back = estimators.sim3_align_to_gt(gauged, tr)
    assert np.allclose(back.w2c, gt.w2c, atol=1e-6)
    assert np.allclose(back.depth, gt.depth, atol=1e-5)


def test_pose_backend_with_exact_poses_matches_gt_pose_rung():
    tr = synthetic.generate(seed=4, T=12, H=16, W=16)
    base, o0, _, _ = variants.build(tr, {"preset": "V2", "semantics": "none"})
    noise0 = {"backend": "gt_noise", "depth_rel_std": 0.0, "depth_frame_scale_std": 0.0}
    got, o1, cams, _ = variants.build(
        tr, {"preset": "V2", "semantics": "none", "pose": "est", "pose_backend": noise0}
    )
    assert np.allclose(cams["w2c"], tr.w2c, atol=1e-6)

    # the est-pose rung picks its own grid origin (may differ by a voxel at a floor boundary), so
    # compare occupied cells in world voxel coordinates
    def cells(lab, origin):
        t, x, y, z = np.nonzero(lab >= L.OCC_UNLABELED)
        return set(zip(t, x + origin[t, 0], y + origin[t, 1], z + origin[t, 2], strict=True))

    lo, hi = np.maximum(o0, o1), np.minimum(o0, o1) + np.asarray(tr.grid_dims)

    def inside(c):  # both grids see this world cell
        return {
            (t, x, y, z)
            for t, x, y, z in c
            if (lo[t] <= (x, y, z)).all() and ((x, y, z) < hi[t]).all()
        }

    assert np.abs(o0 - o1).max() <= 1
    assert inside(cells(base, o0)) == inside(cells(got, o1))


def test_est_pose_rung_exports_gt_cameras_by_default(traj):
    """cameras=gt (default): grid placement and conditioning come from the GT cameras while the
    voxels are fused with the estimated poses, so pose error moves voxels, not cameras."""
    from w3d.labels import variants

    drift = {
        "backend": "gt_noise",
        "depth_rel_std": 0.0,
        "depth_frame_scale_std": 0.0,
        "pose_rot_std_deg": 2.0,
    }
    spec = {
        "preset": "V2",
        "semantics": "none",
        "pose": "est",
        "depth": drift,
        "pose_align": "sim3",
    }
    labels, origin, cams, dp = variants.build(traj, spec)
    assert np.allclose(cams["w2c"], traj.w2c)
    assert dp is not None and not np.allclose(dp.w2c, traj.w2c)  # fusion saw the drifted poses
    if traj.gt_grid_origin is not None:
        assert np.array_equal(origin, traj.gt_grid_origin)
    est_labels, est_origin, est_cams, _ = variants.build(traj, {**spec, "cameras": "est"})
    assert np.allclose(est_cams["w2c"], dp.w2c)


def test_est_pose_with_gt_cameras_requires_gauge_removal():
    from w3d.labels import variants

    with pytest.raises(ValueError, match="sim3"):
        variants.resolve({"preset": "V4", "pose_align": None})
    assert variants.resolve("V4")["cameras"] == "gt"
    assert variants.resolve("V4")["pose_align"] == "sim3"
    assert variants.resolve({"preset": "V4", "cameras": "est"})["cameras"] == "est"
    assert variants.resolve("V2")["cameras"] == "gt"
