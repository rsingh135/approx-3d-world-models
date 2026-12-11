"""Habitat-Sim adapter (HM3D / Replica): realistic indoor scenes, revisit-heavy navigation.

Runs inside containers/habitat.def (habitat-sim headless, EGL). Written against the habitat-sim
0.3.x Python API; the smoke stage (`stage: smoke`, env habitat) is the first real check, and the
convention test there (V2-from-GT-depth precision ~1, GT grid vs rendered depth) must pass before
any Phase B/C node uses this environment.

Conventions converted here:
- habitat world is y-up; we rotate to z-up: (x, y, z) -> (x, -z, y).
- habitat sensors are OpenGL cameras (y up, -z forward); converted to OpenCV.
- depth sensor returns z-depth in metres.

GT 3D: scene mesh voxelised with trimesh at `voxel_size` (surface occupancy). GT semantics per
voxel come from fusing the semantic sensor over the episode (category index), so voxels never
seen keep OCC_UNLABELED. V1 vs V0 therefore measures image-derived vs engine semantics on seen
surfaces, and V1 vs V2 still isolates occluded geometry.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from w3d.envs.base import save_npz
from w3d.geometry import observe_frame, to_lattice
from w3d.schema import ActionSpec, LabelClasses, Trajectory, grid_origin_for

ACTIONS = ["move_forward", "turn_left", "turn_right"]
YUP_TO_ZUP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def _quat_to_R(q) -> np.ndarray:
    w, x, y, z = q.w, q.x, q.y, q.z
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def make_sim(
    scene: str,
    dataset_cfg: str | None,
    H: int,
    W: int,
    hfov: float,
    sensor_height: float,
    step: float,
    turn_deg: float,
):
    import habitat_sim

    backend = habitat_sim.SimulatorConfiguration()
    backend.scene_id = scene
    if dataset_cfg:
        backend.scene_dataset_config_file = dataset_cfg
    backend.enable_physics = False
    specs = []
    for uuid, st in (
        ("color", habitat_sim.SensorType.COLOR),
        ("depth", habitat_sim.SensorType.DEPTH),
        ("semantic", habitat_sim.SensorType.SEMANTIC),
    ):
        s = habitat_sim.CameraSensorSpec()
        s.uuid, s.sensor_type, s.resolution = uuid, st, [H, W]
        s.position = [0.0, sensor_height, 0.0]
        s.hfov = hfov
        specs.append(s)
    agent = habitat_sim.agent.AgentConfiguration()
    agent.sensor_specifications = specs
    agent.action_space = {
        "move_forward": habitat_sim.agent.ActionSpec(
            "move_forward", habitat_sim.agent.ActuationSpec(amount=step)
        ),
        "turn_left": habitat_sim.agent.ActionSpec(
            "turn_left", habitat_sim.agent.ActuationSpec(amount=turn_deg)
        ),
        "turn_right": habitat_sim.agent.ActionSpec(
            "turn_right", habitat_sim.agent.ActuationSpec(amount=turn_deg)
        ),
    }
    return habitat_sim.Simulator(habitat_sim.Configuration(backend, [agent]))


def _c2w_cv_zup(sensor_state) -> np.ndarray:
    c2w = np.eye(4)
    c2w[:3, :3] = _quat_to_R(sensor_state.rotation)
    c2w[:3, 3] = np.asarray(sensor_state.position)
    return YUP_TO_ZUP @ c2w @ GL_TO_CV


def rollout(sim, T: int, rng, goal_radius: float = 0.3) -> dict:
    """Out-and-back episode: navigate to random goals, then retrace to earlier waypoints (revisits)."""
    import habitat_sim

    pf = sim.pathfinder
    agent = sim.get_agent(0)
    start = pf.get_random_navigable_point()
    st = habitat_sim.AgentState()
    st.position = start
    agent.set_state(st)
    follower = habitat_sim.nav.GreedyGeodesicFollower(pf, agent, goal_radius=goal_radius)
    waypoints = [start]
    frames = {"rgb": [], "depth": [], "sem": [], "c2w": [], "act": []}
    plan: list = []
    obs = sim.get_sensor_observations()
    while len(frames["rgb"]) < T:
        if not plan:
            go_back = len(waypoints) > 2 and rng.random() < 0.5
            goal = (
                waypoints[rng.integers(0, len(waypoints) - 1)]
                if go_back
                else pf.get_random_navigable_point()
            )
            try:
                plan = [a for a in follower.find_path(goal) if a is not None]
            except habitat_sim.errors.GreedyFollowerError:
                plan = []
            if not go_back:
                waypoints.append(goal)
            if not plan:
                plan = ["turn_left"] * int(rng.integers(1, 6))
        a = plan.pop(0)
        s = agent.get_state().sensor_states["color"]
        frames["rgb"].append(obs["color"][..., :3])
        frames["depth"].append(obs["depth"].astype(np.float32))
        frames["sem"].append(obs["semantic"].astype(np.int64))
        frames["c2w"].append(_c2w_cv_zup(s))
        frames["act"].append(ACTIONS.index(a))
        obs = sim.step(a)
    return {k: np.stack(v) for k, v in frames.items()}


def semantic_lut(sim, num_categories: int) -> np.ndarray:
    """Instance id -> category index (clipped to num_categories-1; unknown -> -1)."""
    objs = sim.semantic_scene.objects
    max_id = max((int(o.semantic_id) for o in objs if o is not None), default=0)
    lut = np.full(max_id + 1, -1, np.int64)
    for o in objs:
        if o is None or o.category is None:
            continue
        lut[int(o.semantic_id)] = min(int(o.category.index()), num_categories - 1)
    return lut


def mesh_occupancy(mesh_path: str, voxel_size: float) -> tuple[np.ndarray, np.ndarray]:
    """Surface-occupied lattice keys of the scene mesh in z-up world, (N, 3) and lattice min."""
    import trimesh

    mesh = trimesh.load(mesh_path, force="mesh")
    mesh.apply_transform(YUP_TO_ZUP)
    pts, _ = trimesh.sample.sample_surface_even(mesh, int(mesh.area / (voxel_size**2) * 8))
    keys = np.unique(to_lattice(pts, voxel_size), axis=0)
    return keys, keys.min(0)


def build_trajectory(scene: str, cfg: dict, rng, ep_id: str) -> Trajectory:
    H, W = cfg.get("height", 256), cfg.get("width", 256)
    hfov = cfg.get("hfov", 90.0)
    vs = cfg.get("voxel_size", 0.1)
    dims = tuple(cfg.get("grid_dims", (48, 48, 32)))
    T = cfg.get("episode_len", 400)
    ncat = cfg.get("num_categories", 41)
    sim = make_sim(
        scene,
        cfg.get("scene_dataset_config"),
        H,
        W,
        hfov,
        cfg.get("sensor_height", 1.25),
        cfg.get("step", 0.25),
        cfg.get("turn_deg", 10.0),
    )
    try:
        fr = rollout(sim, T, rng)
        lut = semantic_lut(sim, ncat)
    finally:
        sim.close()
    f = W / 2 / np.tan(np.radians(hfov) / 2)
    K = np.tile(np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]]), (T, 1, 1))
    w2c = np.linalg.inv(fr["c2w"])
    sem_ids = lut[np.clip(fr["sem"], 0, len(lut) - 1)]
    sem = np.where(sem_ids >= 0, LabelClasses.semantic(np.clip(sem_ids, 0, None)), -1).astype(
        np.int16
    )

    occ_keys, _ = mesh_occupancy(scene, vs)
    centers = fr["c2w"][:, :3, 3]
    origin = grid_origin_for(centers, vs, dims)
    # per-voxel GT semantics: fuse semantic sensor over the whole episode with GT depth
    obs = [
        observe_frame(fr["depth"][t], K[t], w2c[t], sem[t], vs, stride=2, carve=False)
        for t in range(T)
    ]
    sem_keys = np.concatenate([o.occ_keys for o in obs])
    sem_vals = np.concatenate([o.occ_sem for o in obs])
    sem_map = dict(zip(map(tuple, sem_keys), sem_vals))  # noqa: B905 (py3.9 container)
    occ_sem = np.array(
        [sem_map.get(tuple(k), LabelClasses.OCC_UNLABELED) for k in occ_keys], np.int16
    )
    gt = np.full((T, *dims), LabelClasses.FREE, np.int16)
    for t in range(T):
        idx = occ_keys - origin[t]
        ok = ((idx >= 0) & (idx < np.asarray(dims))).all(1)
        gt[t][tuple(idx[ok].T)] = occ_sem[ok]
    return Trajectory(
        env="habitat",
        episode_id=ep_id,
        rgb=fr["rgb"].astype(np.uint8),
        K=K,
        w2c=w2c,
        actions=fr["act"][:, None].astype(np.int64),
        action_spec=ActionSpec(["nav"], [len(ACTIONS)]),
        voxel_size=vs,
        grid_dims=dims,
        depth=fr["depth"],
        semantics=sem,
        gt_grid=gt,
        gt_grid_origin=origin,
        num_gt_semantic=ncat,
        meta={"scene": scene},
    )


def collect(cfg: dict, out_dir: Path, split: str, n: int, seed: int) -> None:
    scenes = sorted(Path(cfg["scenes_dir"]).glob(cfg.get("scene_glob", "*/*.basis.glb")))
    splits = cfg.get("scene_splits", {"train": 0.8, "val": 0.1, "test": 0.1})
    a = int(len(scenes) * splits["train"])
    b = a + int(len(scenes) * splits["val"])
    pool = {"train": scenes[:a], "val": scenes[a:b], "test": scenes[b:]}[split]
    assert pool, f"no habitat scenes for split {split} under {cfg['scenes_dir']}"
    rng = np.random.default_rng(seed)
    for i in range(n):
        scene = str(pool[i % len(pool)])
        ep = f"hab_{split}_{seed}_{i:05d}"
        if not (out_dir / f"{ep}.npz").exists():
            save_npz(build_trajectory(scene, cfg, rng, ep), out_dir)
