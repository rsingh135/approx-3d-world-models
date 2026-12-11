from w3d import config as C


def _cfg(eval_cfg=None):
    return {
        "env": "carla",
        "env_cfg": {"collector_version": 4, "voxel_size": 1.0},
        "data": {"train": 2, "val": 1, "test": 1, "seed": 0},
        "eval": eval_cfg or {},
    }


def test_test_env_overrides_only_the_test_split():
    base, over = _cfg(), _cfg({"test_env": {"collector_version": 5, "ground_offset_m": 0.2}})
    for split in ("train", "val"):
        assert C.episodes_key(over, split) == C.episodes_key(base, split)
    assert C.split_env_cfg(over, "test") == {
        "collector_version": 5,
        "voxel_size": 1.0,
        "ground_offset_m": 0.2,
    }
    assert C.episodes_key(over, "test") != C.episodes_key(base, "test")


def test_test_env_matches_a_config_that_sets_the_same_env():
    over = _cfg({"test_env": {"collector_version": 5, "ground_offset_m": 0.2}})
    direct = _cfg()
    direct["env_cfg"] = {"collector_version": 5, "voxel_size": 1.0, "ground_offset_m": 0.2}
    assert C.digest(C.episodes_key(over, "test")) == C.digest(C.episodes_key(direct, "test"))
