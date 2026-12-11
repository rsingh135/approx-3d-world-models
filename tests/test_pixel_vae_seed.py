import copy

from w3d import config as C
from w3d import pixel_vae as PV

FT = {"finetune": True, "args": ["--total-steps", 10000, "--batch-size", 8]}


def _cfg(seed=0, vae=None):
    return {
        "env": "gta",
        "seed": seed,
        "label": "no3d",
        "env_cfg": {"voxel_size": 1.0},
        "data": {"train": 2, "val": 1, "test": 1, "seed": 0},
        "train": {"components": {"vae_pixel": copy.deepcopy(vae or FT)}},
    }


def test_vae_seed_defaults_to_the_run_seed_and_keeps_old_keys():
    assert PV.vae_seed(_cfg(seed=3)) == 3
    assert PV.out_dir(_cfg(seed=0)) != PV.out_dir(_cfg(seed=1))


def test_pinned_vae_seed_reuses_the_seed0_vae():
    pinned = _cfg(seed=1, vae={**FT, "seed": 0})
    assert PV.vae_seed(pinned) == 0
    assert PV.out_dir(pinned) == PV.out_dir(_cfg(seed=0))
    assert C.train_dir(pinned) != C.train_dir(_cfg(seed=0))  # the world model still retrains
