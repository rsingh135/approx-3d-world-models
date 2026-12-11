import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from w3d.envs import synthetic
from w3d.envs.base import load_npz, save_npz
from w3d.eval.metrics import find_revisits, memory_decay, psnr, ssim
from w3d.persist_export import action_bits, camera_fields
from w3d.summary import parse

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = os.environ.get(
    "PERSIST_SAMPLE_LEVEL"
)  # optional: dir with dataset_params.json + level_001/


def test_npz_round_trip(tmp_path):
    t = synthetic.generate(seed=1, T=8, H=24, W=24)
    p = save_npz(t, tmp_path)
    u = load_npz(p)
    assert u.episode_id == t.episode_id and u.action_spec == t.action_spec
    assert np.array_equal(u.gt_grid, t.gt_grid) and np.allclose(u.w2c, t.w2c)


def test_revisits_found_on_out_and_back():
    t = synthetic.generate(seed=2, T=32, H=16, W=16)
    rev = find_revisits(t.w2c, radius=2.0, max_angle_deg=180, min_gap=4)
    assert rev, "out-and-back path must produce revisits"
    assert all(g >= 4 for _, _, g in rev)


def test_image_metrics_sane():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
    assert psnr(a, a) > 90 and ssim(a, a) == pytest.approx(1.0)
    b = np.clip(a.astype(int) + rng.integers(-40, 40, a.shape), 0, 255).astype(np.uint8)
    assert ssim(a, b) < 1.0
    rows = memory_decay(np.stack([a, b, a]), np.stack([a, a, a]), [(2, 0, 2)], bins=(0, 4))
    assert rows[0]["n"] == 1 and rows[0]["psnr_gt"] > 90


def test_action_bits_luanti_style_and_onehot():
    t = synthetic.generate(seed=0, T=6, H=16, W=16)
    bits = action_bits(t)  # move card 2 -> 1 bit, turn card 3 -> 3 one-hot
    assert bits.shape == (6, 4) and bits.dtype == bool
    assert (bits[:, 1:].sum(1) == 1).all()


@pytest.mark.skipif(
    not SAMPLE, reason="set PERSIST_SAMPLE_LEVEL to a downloaded persist-eval-sample dir"
)
def test_export_camera_fields_match_persist():
    from w3d.envs import luanti

    tr = luanti.load_level(
        Path(SAMPLE), "level_001", "level_001", {"max_frames": 12, "render_gt_depth": False}
    )
    d = np.load(Path(SAMPLE) / "level_001" / "data.npz")
    f = camera_fields(
        tr.w2c, tr.K, tr.rgb.shape[1:3], tr.gt_grid_origin, tr.grid_dims, tr.voxel_size
    )
    assert np.allclose(f["obs_voxel_center"], d["obs_voxel_center"][:12])
    assert np.allclose(f["cam_pos"], d["cam_pos"][:12], atol=1e-4)
    assert np.allclose(f["cam_pos_local"], d["cam_pos_local"][:12], atol=1e-5)
    assert np.allclose(f["extrinsics_global"], d["extrinsics_global"][:12], atol=1e-3)
    assert np.allclose(f["extrinsics_local"], d["extrinsics_local"][:12], atol=1e-4)
    assert np.allclose(f["intrinsics"], d["intrinsics"][:12], atol=1e-5)
    assert np.allclose(f["fov_x"], d["fov_x"][:12], atol=1e-5)


def test_smoke_stage_end_to_end(tmp_path):
    cfg = yaml.safe_load((ROOT / "experiment.yaml").read_text())
    cfg.update(name="pytest-smoke", stage="smoke", env="synthetic")
    p = tmp_path / "experiment.yaml"
    p.write_text(yaml.safe_dump(cfg))
    env = {**os.environ, "W3D_CACHE": str(tmp_path / "cache")}
    r = subprocess.run(
        [sys.executable, "-m", "w3d.cli", "run", str(p)], env=env, capture_output=True, text=True
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    s = parse(r.stdout)
    assert s["status"] == "ok"
    assert s["metrics"]["smoke/v2_gt_occ_precision"] >= 0.9
    assert s["metrics"]["smoke/export_ok"] is True
    json.dumps(s)


def test_cli_only_flag_keeps_config_positional(tmp_path):
    """containers/entry.sh calls `w3d run --only collect <cfg>`; the path must not be eaten."""
    cfg = yaml.safe_load((ROOT / "experiment.yaml").read_text())
    cfg.update(name="pytest-only", stage="smoke", env="synthetic")
    cfg["data"] = {"train": 0, "val": 1, "test": 0, "seed": 0}
    p = tmp_path / "experiment.yaml"
    p.write_text(yaml.safe_dump(cfg))
    env = {**os.environ, "W3D_CACHE": str(tmp_path / "cache")}
    r = subprocess.run(
        [sys.executable, "-m", "w3d.cli", "run", "--only", "collect", str(p)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert parse(r.stdout)["stages"] == ["collect"]


def test_export_video_keeps_frame_size(tmp_path):
    """PERSIST's pixel VAE asserts the exact frame size; the writer must not pad to 16."""
    import imageio.v3 as iio

    from w3d.labels import variants
    from w3d.persist_export import export

    t = synthetic.generate(seed=4, T=6, H=360, W=640)
    lab, origin, cams, _ = variants.build(t, "V0")
    export([(t, lab, origin, cams)], tmp_path, 8, t.grid_dims)
    vid = iio.imread(tmp_path / "raw" / t.env / t.episode_id / "rgb.mp4", plugin="pyav")
    assert vid.shape[1:3] == (360, 640), vid.shape


def test_export_voxel_npz_carries_the_central_crop_for_the_camera_trainer(tmp_path):
    from w3d.labels import variants
    from w3d.persist_export import CROPPED_VOXEL_SHAPE, export

    t = synthetic.generate(seed=5, T=4, H=360, W=640)
    lab, origin, cams, _ = variants.build(t, "V0")
    export([(t, lab, origin, cams)], tmp_path, 8, t.grid_dims)
    with np.load(tmp_path / "voxel_classes" / f"{t.episode_id}.npz") as z:
        assert z["cropped_voxel"].shape == (t.T, *CROPPED_VOXEL_SHAPE)
        c = [(d - s) // 2 for d, s in zip(t.grid_dims, CROPPED_VOXEL_SHAPE, strict=True)]
        ref = z["node_classes"][:, c[0] : c[0] + 4, c[1] : c[1] + 4, c[2] : c[2] + 4]
        assert np.array_equal(z["cropped_voxel"], ref)


def test_floor_latent_std_only_touches_zero_channels(tmp_path):
    from w3d import persist_train as PT

    p = tmp_path / "latent_stats.npz"
    np.savez(
        p,
        voxel_mean=np.zeros(3, np.float32),
        voxel_std=np.array([0.0, 1e-9, 0.5], np.float32),
        pixel_mean=np.zeros(2, np.float32),
        pixel_std=np.array([0.3, 0.7], np.float32),
    )
    assert PT.floor_latent_std(p) == ["voxel"]
    d = np.load(p)
    assert d["voxel_std"].tolist() == [1.0, 1.0, 0.5]
    assert d["pixel_std"].tolist() == pytest.approx([0.3, 0.7])
    assert PT.floor_latent_std(p) == []


def test_missing_latents_lists_levels_without_files(tmp_path):
    from w3d import persist_train as PT

    (tmp_path / "metadata.csv").write_text("sha256,local_path\nlevel_a,raw/a\nlevel_b,raw/b\n")
    for kind in ("pixel", "voxel"):
        (tmp_path / f"{kind}_latents").mkdir()
        (tmp_path / f"{kind}_latents" / "level_a.safetensors").write_bytes(b"x")
    (tmp_path / "voxel_latents" / "level_b.safetensors").write_bytes(b"x")
    assert PT.missing_latents(tmp_path) == {"pixel": ["level_b"]}
    (tmp_path / "pixel_latents" / "level_b.safetensors").write_bytes(b"x")
    assert PT.missing_latents(tmp_path) == {}


def test_release_gpu_runs_between_stages(monkeypatch):
    """cli.run frees reserved GPU memory after every stage (V3 OOM: DA3 memory held into train)."""
    import w3d.stages as st
    from w3d import cli

    calls = []
    monkeypatch.setattr(st, "RUNNERS", {"smoke": lambda cfg, S: calls.append("stage")})
    monkeypatch.setattr(st, "release_gpu", lambda: calls.append("release"))
    monkeypatch.setattr(
        cli.config, "load", lambda p: {"stages": ["smoke"], "name": "t", "env": "x"}
    )
    monkeypatch.setattr(cli, "Summary", lambda cfg: type("S", (), {"emit": lambda *a, **k: None})())
    assert cli.run("x.yaml") == 0
    assert calls == ["stage", "release"]
    st.release_gpu()  # the real one is a no-op without CUDA


def test_pixel_vae_frames_and_cache_key(tmp_path, monkeypatch):
    from w3d import config as C
    from w3d import pixel_vae as PV

    eps = tmp_path / "eps"
    trajs = [synthetic.generate(seed=s, T=10, H=16, W=24) for s in range(2)]
    for t in trajs:
        save_npz(t, eps)
    out = PV.extract_frames(eps, tmp_path / "frames.npy", stride=2)
    arr = np.load(out, mmap_mode="r")
    assert arr.shape == (10, 16, 24, 3) and arr.dtype == np.uint8  # 5 + 5 frames
    np.testing.assert_array_equal(arr[5], trajs[1].rgb[0])

    monkeypatch.setenv("W3D_CACHE", str(tmp_path / "cache"))
    cfg = yaml.safe_load(Path("experiment.yaml").read_text())
    cfg.update(env="synthetic", env_cfg=cfg["envs"]["synthetic"])
    assert not PV.finetuned(cfg)
    ft = {**cfg, "train": {**cfg["train"], "components": {"vae_pixel": {"finetune": True}}}}
    other_label = {**ft, "label": "V0"}
    assert PV.finetuned(ft)
    # shared across label rungs, distinct from other env data
    assert PV.out_dir(ft) == PV.out_dir(other_label)
    assert PV.out_dir(ft) != PV.out_dir({**ft, "data": {**ft["data"], "train": 99}})
    assert PV.out_dir(ft).parent == C.cache_root() / "pixel_vae" / "synthetic"
