import json
from pathlib import Path

import numpy as np
import pytest

from w3d import persist_train as PT

ROOT = Path(__file__).resolve().parents[1]
PIPE = ROOT / "third_party/PERSIST/pipelines/persist_S_pipeline"
SHAPE = PT.DataShape(num_classes=2093, grid=48, action_dim=23, frame_hw=(360, 640))

pytestmark = pytest.mark.skipif(not PIPE.exists(), reason="PERSIST submodule missing")


def test_tyro_flags_cover_nested_bool_tuple_and_int_typed_floats():
    mod = PT.load_model_configs(PIPE)
    flags = PT.tyro_flags(
        "denoiser", PT.configured(mod, "FrameDepthStackPixelDitDenoiserArgs", SHAPE)
    )
    s = " ".join(flags)
    assert "--denoiser.aggregation-config.feature-dim 32" in s  # nested dataclass
    assert "--denoiser.no-flash-attn" in s and "--denoiser.qk-rms-norm" in s  # bools both ways
    assert "--denoiser.raster-cond-shape 32 36 64" in s  # tuple, from our frame size
    assert "--denoiser.mlp-ratio 4 " in s + " "  # `int = 4.0` must not reach tyro as 4.0
    assert "--denoiser.action-cond-dim 23" in s
    assert "aggregation-config.output-dim" not in s  # Optional[...] = None is left to the default


def test_component_args_put_subcommand_last_and_save_at_the_end(tmp_path):
    args = PT.component_args(
        "diffuser_voxel",
        SHAPE,
        PIPE,
        ["--total-steps", 200, "--batch-size", 2],
        data=tmp_path / "data",
        out_dir=tmp_path / "out",
        seed=0,
    )
    i_sub = args.index("diffusion:diffusion-forcing")
    assert i_sub > args.index("--total-steps") and i_sub > args.index("--denoiser.input-x")
    assert args[args.index("--i-save") + 1] == "200"
    assert args[args.index("--denoiser.input-x") + 1] == "12"  # 48 / 4
    assert (
        "--diffusion.noise-cond" in args and args[args.index("--diffusion.noise-cond") + 1] == "0.1"
    )
    vae = PT.component_args("vae_voxel", SHAPE, PIPE, [], data=tmp_path, out_dir=tmp_path, seed=1)
    assert vae[vae.index("--encoder.in-channels") + 1] == "2093"
    assert vae[vae.index("--decoder.out-channels") + 1] == "2093"
    assert vae[vae.index("--encoder.input-z") + 1] == "48"
    assert "diffusion:" not in " ".join(vae)
    with pytest.raises(AssertionError):
        PT.component_args(
            "diffuser_pixel", SHAPE, PIPE, [], data=tmp_path, out_dir=tmp_path, seed=0
        )


def test_write_pipeline_rewrites_shapes_and_stats(tmp_path):
    stats = tmp_path / "latent_stats.npz"
    np.savez(
        stats,
        voxel_mean=np.zeros(48),
        voxel_std=np.ones(48),
        pixel_mean=np.full(16, 0.5),
        pixel_std=np.full(16, 2.0),
    )
    shape = PT.DataShape(num_classes=17, grid=32, action_dim=11, frame_hw=(250, 300))
    dst = PT.write_pipeline(PIPE, tmp_path / "pipeline", shape, stats)
    cfg = json.loads((dst / "pipeline.json").read_text())["args"]
    assert cfg["latent_normalization_stats"]["pixel"]["std"] == [2.0] * 16
    assert cfg["voxel_sampler"]["args"]["noise_cond"] == 0.1  # samplers untouched
    mod = PT.load_model_configs(dst)
    assert mod.ResNetEncoderArgs().in_channels == 17 and mod.ResNetEncoderArgs().input_y == 32
    assert (
        mod.VoxelDitDenoiserArgs().input_x == 8
        and mod.VoxelDitDenoiserArgs().pixel_cond_shape == (16, 25, 30)
    )
    assert mod.FrameDepthStackPixelDitDenoiserArgs().raster_cond_shape == (32, 25, 30)
    assert (
        mod.CameraTransformerArgs().voxel_vocab_size == 17
        and mod.CameraTransformerArgs().action_cond_dim == 11
    )
    assert mod.VoxelClassEmbedderArgs().num_embeddings == 17
    assert mod.ViTVaeArgs().input_height == 250
    # the published values that our data does not decide are kept
    assert (
        mod.VoxelDitDenoiserArgs().camera_cond_dim == 10
        and mod.CameraTransformerArgs().cam_fov_output_rep == "delta"
    )


def test_latest_checkpoint_and_inference_paths(tmp_path):
    for comp, steps in (
        ("vae_voxel", (100, 1000, 300)),
        ("camera", (50,)),
        ("diffuser_voxel", (20,)),
        ("diffuser_pixel", (20,)),
    ):
        for st in steps:
            d = tmp_path / comp / f"{comp}-uid-abc" / "checkpoints" / f"checkpoint_{st}"
            d.mkdir(parents=True)
            (d / "model.safetensors").write_bytes(b"")
            (d / "model_1.safetensors").write_bytes(b"")
    # an unfinished save (no model.safetensors) must not win
    (tmp_path / "vae_voxel" / "vae_voxel-uid-abc" / "checkpoints" / "checkpoint_5000").mkdir()
    assert PT.latest_checkpoint(tmp_path / "vae_voxel").name == "checkpoint_1000"
    ck = PT.trained_checkpoints(tmp_path, Path("/hf/pixel_vae/model.safetensors"))
    assert set(ck) == set(PT.MODEL_KEYS)
    assert ck["voxel_decoder"].name == "model_1.safetensors" and "checkpoint_1000" in str(
        ck["voxel_decoder"]
    )
    assert (
        ck["voxel_class_embedder"].parent.name == "checkpoint_20"
        and ck["pixel_vae"].name == "model.safetensors"
    )
    with pytest.raises(AssertionError):
        PT.latest_checkpoint(tmp_path / "nothing")


def test_validation_guard_disables_validation_when_split_cannot_fill_a_batch(tmp_path):
    (tmp_path / "metadata.csv").write_text(
        "sha256,local_path,validation_set\na,x,False\nb,y,False\nc,z,True\n"
    )
    args = ["--total-steps", "200", "--batch-size", "2"]
    assert PT.validation_guard(tmp_path, args) == args + ["--i-val", "0"]
    assert PT.validation_guard(tmp_path, ["--batch-size", "1"]) == ["--batch-size", "1"]
    user = ["--batch-size", "2", "--i-val", "25"]
    assert PT.validation_guard(tmp_path, user) == user  # explicit choice wins
    assert PT.validation_guard(tmp_path / "missing", args) == args
    full = PT.component_args(
        "vae_voxel", SHAPE, PIPE, args, data=tmp_path, out_dir=tmp_path, seed=0
    )
    assert full[-2:] == ["--i-val", "0"]


def test_latent_trainers_skip_bad_frame_heuristics_unless_asked(tmp_path):
    for comp in PT.LATENT_TRAINERS:
        args = PT.component_args(
            comp,
            SHAPE,
            PIPE,
            [],
            data=tmp_path,
            out_dir=tmp_path,
            seed=0,
            voxel_decoder_ckpt=tmp_path / "dec.safetensors",
        )
        pre_sub = (
            args[: args.index("diffusion:diffusion-forcing")]
            if "diffusion:diffusion-forcing" in args
            else args
        )
        assert pre_sub[-1] == "--no-remove-bad-frames", comp
    vae = PT.component_args("vae_voxel", SHAPE, PIPE, [], data=tmp_path, out_dir=tmp_path, seed=0)
    assert "--no-remove-bad-frames" not in vae
    kept = PT.component_args(
        "camera", SHAPE, PIPE, ["--remove-bad-frames"], data=tmp_path, out_dir=tmp_path, seed=0
    )
    assert "--no-remove-bad-frames" not in kept and "--remove-bad-frames" in kept


def test_drop_optimizer_state_keeps_weights(tmp_path):
    ck = tmp_path / "checkpoint_200"
    ck.mkdir()
    for name in ("model.safetensors", "model_1.safetensors", "ema.safetensors", "optimizer.bin"):
        (ck / name).write_bytes(b"x")
    assert PT.drop_optimizer_state(ck) == ["optimizer.bin"]
    assert sorted(p.name for p in ck.iterdir()) == [
        "ema.safetensors",
        "model.safetensors",
        "model_1.safetensors",
    ]
    assert PT.drop_optimizer_state(ck) == []


def _safetensors(path, nbytes=16):
    import json

    header = json.dumps({"mean": {"dtype": "BF16", "shape": [8], "data_offsets": [0, nbytes]}})
    path.write_bytes(len(header).to_bytes(8, "little") + header.encode() + b"\0" * nbytes)


def test_prune_corrupt_latents_unmarks_zeroed_files_only(tmp_path):
    (tmp_path / "pixel_latents").mkdir()
    (tmp_path / "voxel_latents").mkdir()
    _safetensors(tmp_path / "pixel_latents" / "good.safetensors")
    (tmp_path / "pixel_latents" / "zeros.safetensors").write_bytes(b"\0" * 64)  # quota-hit write
    _safetensors(tmp_path / "voxel_latents" / "good.safetensors")
    _safetensors(tmp_path / "voxel_latents" / "zeros.safetensors")
    (tmp_path / "metadata.csv").write_text(
        "sha256,local_path,pixel_latent_generated,voxel_latent_generated,validation_set\n"
        "good,raw/good,True,True,False\n"
        "zeros,raw/zeros,True,True,True\n"
        "missing,raw/missing,True,False,False\n"
    )
    assert PT.prune_corrupt_latents(tmp_path) == {"pixel": ["zeros", "missing"]}
    assert not (tmp_path / "pixel_latents" / "zeros.safetensors").exists()
    assert (tmp_path / "pixel_latents" / "good.safetensors").exists()
    assert (tmp_path / "voxel_latents" / "zeros.safetensors").exists()
    rows = (tmp_path / "metadata.csv").read_text().splitlines()
    assert (
        rows[0] == "sha256,local_path,pixel_latent_generated,voxel_latent_generated,validation_set"
    )
    assert rows[1:] == [
        "good,raw/good,True,True,False",
        "zeros,raw/zeros,False,True,True",
        "missing,raw/missing,False,False,False",
    ]
    assert PT.prune_corrupt_latents(tmp_path) == {}


def test_latest_checkpoint_picks_step(tmp_path):
    from w3d import persist_train as PT

    for step in (5000, 10000, 20000):
        d = tmp_path / "diffuser_pixel" / "run" / "checkpoints" / f"checkpoint_{step}"
        d.mkdir(parents=True)
        (d / "model.safetensors").write_bytes(b"x")
    comp = tmp_path / "diffuser_pixel"
    assert PT.latest_checkpoint(comp).name == "checkpoint_20000"
    assert PT.latest_checkpoint(comp, 10000).name == "checkpoint_10000"
    with pytest.raises(AssertionError, match="checkpoint_7"):
        PT.latest_checkpoint(comp, 7)


def test_summary_carries_provenance():
    from w3d.summary import Summary

    s = Summary({"name": "x", "env": "synthetic", "stages": ["smoke"], "seed": 0})
    prov = s.data["provenance"]
    assert prov["git_sha"] and prov["persist_commit"] == "b37a211667b9c2fb27174790f517cc7019cf103b"
    assert "torch" in prov and "python" in prov
