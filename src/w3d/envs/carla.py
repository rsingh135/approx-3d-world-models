"""CARLA adapter: outdoor driving, larger scale, continuous control, dynamic actors.

Runs inside containers/carla.def (CARLA 0.9.15 server `-RenderOffScreen` + Python client). Written
against the 0.9.15 API; the smoke stage is the first real check (same convention tests as habitat).

Conventions converted here:
- UE world is left-handed (x fwd, y right, z up); we flip y to get a right-handed z-up world.
- sensor transforms are UE camera frames (x fwd, y right, z up) -> OpenCV.
- depth image decoding per CARLA docs: (R + G*256 + B*256^2) / (256^3 - 1) * 1000 m.

Actions: autopilot/BasicAgent controls are discretised to multi-discrete
[steer (7 bins), throttle (3), brake (2)].

Ground alignment (`ground_offset_m`, collector_version >= 5): CARLA roads sit at exactly z = 0, a
voxel boundary, so `floor(p / voxel_size)` put the road in the layer [0, vs) and the map's road top
1 m above the real road (the rasterised road came out at 0.40x its true depth from a 1.6 m camera).
The world is shifted down so the road measured in the first front frame sits `ground_offset_m`
below a boundary: road and sidewalks (+0.15 m) then fill the layer just under z = 0 and the map's
ground top is within `ground_offset_m` of the real surface. Unset keeps the old (unshifted) world.

GT 3D: the front camera plus `gt_rig` surround cameras (GT depth + semantic tags) fused over the
whole episode. This is "near-complete" rather than exact: dynamic actors smear and nothing is
seen from below. That caveat must be reported with every CARLA result.
"""

from __future__ import annotations

import os
import queue
import zlib
from pathlib import Path

import numpy as np

from w3d.envs.base import save_npz
from w3d.geometry import FrameObs, fuse_sequence, observe_frame
from w3d.schema import ActionSpec, LabelClasses, Trajectory, grid_origin_for

FLIP_Y = np.diag([1.0, -1.0, 1.0])
UE_CAM_TO_CV = np.array([[0, 0, 1], [1, 0, 0], [0, -1, 0]], float)
STEER_BINS = np.array([-0.5, -0.25, -0.08, 0.0, 0.08, 0.25, 0.5])
NUM_TAGS = 29  # CARLA 0.9.15 semantic tags


def c2w_from_ue(matrix) -> np.ndarray:
    M = np.asarray(matrix, float)
    out = np.eye(4)
    out[:3, :3] = FLIP_Y @ M[:3, :3] @ UE_CAM_TO_CV
    out[:3, 3] = FLIP_Y @ M[:3, 3]
    return out


ROAD_TAGS = (1, 24)  # CARLA 0.9.15 semantic tags: Roads, RoadLines


def road_height(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, tags: np.ndarray, radius=20.0):
    """Median world z of road pixels within `radius` m of the camera, or None if none are seen."""
    H, W = depth.shape
    v, u = np.mgrid[0:H:2, 0:W:2] + 0.5
    d = depth[::2, ::2]
    ok = (d > 0) & np.isin(tags[::2, ::2], ROAD_TAGS)
    if ok.sum() < 50:
        return None
    pts = np.stack(
        [(u[ok] - K[0, 2]) / K[0, 0], (v[ok] - K[1, 2]) / K[1, 1], np.ones(ok.sum())], -1
    )
    world = (pts * d[ok][:, None]) @ c2w[:3, :3].T + c2w[:3, 3]
    near = np.linalg.norm(world[:, :2] - c2w[:2, 3], axis=1) < radius
    return float(np.median(world[near, 2])) if near.sum() >= 50 else None


def ground_shift(road_z: float | None, vehicle_z: float, offset: float) -> float:
    """World z shift that moves the road to -offset (just under the z = 0 voxel boundary)."""
    return -((vehicle_z if road_z is None else road_z) + offset)


def decode_depth(bgra: np.ndarray) -> np.ndarray:
    b, g, r = (bgra[..., i].astype(np.float64) for i in range(3))
    return ((r + g * 256 + b * 65536) / (256**3 - 1) * 1000.0).astype(np.float32)


def discretise(control) -> list[int]:
    steer = int(np.argmin(np.abs(STEER_BINS - control.steer)))
    throttle = int(np.clip(round(control.throttle * 2), 0, 2))
    return [steer, throttle, int(control.brake > 0.1)]


# Camera-centred map windows to compare, as half-extents in metres (x, y, z): the grid follows the
# camera (grid_origin_for centres it on every frame), so the question is how much of what the
# front camera sees lands inside the window.
WINDOWS = {
    "48cube_1m": (24.0, 24.0, 24.0),
    "48cube_2m": (48.0, 48.0, 48.0),
    "96x96x32_0.5m": (24.0, 24.0, 8.0),
}


def window_coverage(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, stride: int = 8) -> dict:
    """Fraction of valid front-camera depth points inside each camera-centred window in WINDOWS."""
    T, H, W = depth.shape
    v, u = np.mgrid[0:H:stride, 0:W:stride]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
    inside = {k: 0 for k in WINDOWS}
    total = 0
    for t in range(0, T, 4):
        d = depth[t, ::stride, ::stride]
        ok = d > 0
        pts_cam = rays[ok] * d[ok][:, None]
        offs = pts_cam @ c2w[t, :3, :3].T  # world-axis offsets from the camera centre
        total += len(offs)
        for k, half in WINDOWS.items():
            inside[k] += int((np.abs(offs) < np.asarray(half)).all(1).sum())
    return {k: inside[k] / max(total, 1) for k in WINDOWS}


def ego_mask(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, vehicle_ue_inv, box) -> np.ndarray:
    """Pixels whose depth point lies inside the ego vehicle's bounding box (plus margin).

    The surround rig looks down past the roof, so without this the ego car is fused into the
    GT grid along its whole path (carla-fit-probe: the camera's own voxel was class `car` in
    99% of frames of an episode that drove 215 m).
    """
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    ok = depth > 0
    z = depth[ok]
    pts = np.stack([(u[ok] - K[0, 2]) / K[0, 0] * z, (v[ok] - K[1, 2]) / K[1, 1] * z, z], -1)
    world = pts @ c2w[:3, :3].T + c2w[:3, 3]
    ue = world * np.array([1.0, -1.0, 1.0])  # back to UE's left-handed world (FLIP_Y)
    local = ue @ vehicle_ue_inv[:3, :3].T + vehicle_ue_inv[:3, 3]
    inside = (np.abs(local - box[0]) < box[1]).all(1)
    out = np.zeros_like(ok)
    out[ok] = inside
    return out


def build_trajectory(client, town: str, cfg: dict, rng, ep_id: str) -> Trajectory:
    import carla
    from agents.navigation.basic_agent import BasicAgent

    H, W = cfg.get("height", 256), cfg.get("width", 256)
    fov = cfg.get("fov", 90.0)
    T = cfg.get("episode_len", 400)
    vs = cfg.get("voxel_size", 0.5)
    dims = tuple(cfg.get("grid_dims", (96, 96, 32)))
    ground_offset = cfg.get("ground_offset_m")  # None: legacy unshifted world (collector <= 4)
    if ground_offset is not None:
        assert 0 < ground_offset < vs, (
            f"ground_offset_m must be in (0, voxel_size), got {ground_offset}"
        )
    dz = None  # world z shift, fixed from the first front frame
    world = client.load_world(town)
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = cfg.get("dt", 0.1)
    world.apply_settings(settings)
    actors = []
    try:
        bp = world.get_blueprint_library()
        spawns = world.get_map().get_spawn_points()
        start = spawns[int(rng.integers(len(spawns)))]
        vehicle = world.spawn_actor(bp.filter(cfg.get("vehicle", "vehicle.tesla.model3"))[0], start)
        actors.append(vehicle)
        bb = vehicle.bounding_box
        ego_box = (
            np.array([bb.location.x, bb.location.y, bb.location.z]),
            np.array([bb.extent.x, bb.extent.y, bb.extent.z]) + cfg.get("ego_margin_m", 0.3),
        )

        rigs = [("front", carla.Transform(carla.Location(x=1.5, z=1.6)))]
        for k, yaw in enumerate(cfg.get("gt_rig_yaws", [60, 120, 180, 240, 300])):
            rigs.append(
                (
                    f"rig{k}",
                    carla.Transform(carla.Location(z=2.2), carla.Rotation(yaw=yaw, pitch=-10)),
                )
            )
        queues: dict[str, queue.Queue] = {}
        for name, tf in rigs:
            kinds = (
                ("rgb", "depth", "semantic_segmentation")
                if name == "front"
                else ("depth", "semantic_segmentation")
            )
            for kind in kinds:
                b = bp.find(f"sensor.camera.{kind}")
                b.set_attribute("image_size_x", str(W))
                b.set_attribute("image_size_y", str(H))
                b.set_attribute("fov", str(fov))
                s = world.spawn_actor(b, tf, attach_to=vehicle)
                q: queue.Queue = queue.Queue()
                s.listen(q.put)
                queues[f"{name}/{kind}"] = q
                actors.append(s)

        dests = [spawns[int(rng.integers(len(spawns)))].location, start.location]
        f = W / 2 / np.tan(np.radians(fov) / 2)
        K1 = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
        rec = {"rgb": [], "depth": [], "sem": [], "c2w": [], "act": []}
        rig_obs: list[FrameObs] = []
        # settle the spawned car for ~2 s of sim time whatever the tick rate
        warmup = cfg.get(
            "warmup_ticks", round(cfg.get("warmup_s", 2.0) / settings.fixed_delta_seconds)
        )
        for _ in range(warmup):
            world.tick()
            for q in queues.values():
                q.get(timeout=10)
        # The agent plans from the vehicle's current location. In synchronous mode a freshly
        # spawned actor reports (0, 0, 0) until the first tick, so an agent built before the
        # warmup routes from the map origin and steers into the nearest wall (carla-fit-probe:
        # 6 of 8 episodes crashed in the first seconds and sat still for the rest).
        # Lights and stop signs are ignored by default: with no traffic they only park the
        # car for up to ~20 s per light, which adds frames without camera motion.
        agent = BasicAgent(
            vehicle,
            target_speed=cfg.get("target_speed_kmh", 20),
            opt_dict={
                # the PID controllers are tuned per tick; CARLA's default assumes 20 Hz
                "dt": settings.fixed_delta_seconds,
                "ignore_traffic_lights": cfg.get("ignore_traffic_lights", True),
                "ignore_stop_signs": cfg.get("ignore_stop_signs", True),
            },
        )
        agent.set_destination(dests[0])
        leg = 0
        ego_ue_inv = None
        while len(rec["rgb"]) < T:
            if agent.done():  # out-and-back legs produce revisits
                leg += 1
                agent.set_destination(dests[leg % 2])
            control = agent.run_step()
            vehicle.apply_control(control)
            world.tick()
            imgs = {k: q.get(timeout=10) for k, q in queues.items()}
            ego_ue_inv = np.asarray(vehicle.get_transform().get_inverse_matrix(), float)
            for name, _ in rigs:
                dimg = imgs[f"{name}/depth"]
                d = decode_depth(np.frombuffer(dimg.raw_data, np.uint8).reshape(H, W, 4))
                d[d > cfg.get("max_depth", 80.0)] = 0
                tag = np.frombuffer(
                    imgs[f"{name}/semantic_segmentation"].raw_data, np.uint8
                ).reshape(H, W, 4)[..., 2]
                sem = LabelClasses.semantic(tag.astype(np.int64))
                c2w = c2w_from_ue(dimg.transform.get_matrix())
                d[ego_mask(d, K1, c2w, ego_ue_inv, ego_box)] = 0  # the car must not map itself
                if ground_offset is not None:
                    if dz is None:  # rigs follow "front" in `rigs`, so the front frame sets it
                        assert name == "front"
                        rz = road_height(d, K1, c2w, tag)
                        vz = float(vehicle.get_location().z)  # fallback: no road in view
                        dz = ground_shift(rz, vz, ground_offset)
                        print(
                            f"[carla] {ep_id}: road z {rz}, world shifted by {dz:+.3f} m",
                            flush=True,
                        )
                    c2w = c2w.copy()
                    c2w[2, 3] += dz  # after ego_mask, which works in the simulator's world
                if name == "front":
                    rgb = np.frombuffer(imgs["front/rgb"].raw_data, np.uint8).reshape(H, W, 4)[
                        ..., 2::-1
                    ]
                    rec["rgb"].append(rgb.copy())
                    rec["depth"].append(d)
                    rec["sem"].append(sem)
                    rec["c2w"].append(c2w)
                    rec["act"].append(discretise(control))
                rig_obs.append(
                    observe_frame(d, K1, np.linalg.inv(c2w), sem, vs, stride=4, carve=True)
                )
    finally:
        # One batched call with a short timeout: after a server crash each per-actor destroy()
        # waited out the full 120 s client timeout (8 actors = 16 min before the restart).
        client.set_timeout(10.0)
        try:
            client.apply_batch_sync([carla.command.DestroyActor(a) for a in actors])
            settings.synchronous_mode = False
            world.apply_settings(settings)
        except RuntimeError as e:  # server gone; the error that got us here still propagates
            print(f"[carla] cleanup skipped: {e}", flush=True)
        finally:
            client.set_timeout(120.0)

    c2w = np.stack(rec["c2w"])
    w2c = np.linalg.inv(c2w)
    origin = grid_origin_for(c2w[:, :3, 3], vs, dims)
    gt = fuse_sequence(rig_obs, origin, dims, past=None, future=None)
    return Trajectory(
        env="carla",
        episode_id=ep_id,
        rgb=np.stack(rec["rgb"]),
        K=np.tile(K1, (T, 1, 1)),
        w2c=w2c,
        actions=np.asarray(rec["act"], np.int64),
        action_spec=ActionSpec(["steer", "throttle", "brake"], [7, 3, 2]),
        voxel_size=vs,
        grid_dims=dims,
        depth=np.stack(rec["depth"]),
        semantics=np.stack(rec["sem"]).astype(np.int16),
        gt_grid=gt,
        gt_grid_origin=origin,
        num_gt_semantic=NUM_TAGS,
        meta={
            "town": town,
            "gt_kind": "multiview_fused",
            "ground_shift_m": dz,  # added to every world z (None: unshifted)
            "path_length_m": float(np.linalg.norm(np.diff(c2w[:, :3, 3], axis=0), axis=1).sum()),
            "window_coverage": window_coverage(np.stack(rec["depth"]), K1, c2w),
        },
    )


def collect(cfg: dict, out_dir: Path, split: str, n: int, seed: int) -> None:
    import carla

    towns = cfg.get(
        "towns",
        {
            # only the towns inside carlasim/carla:0.9.15; Town06/07/11/12 need AdditionalMaps
            "train": ["Town01", "Town02", "Town03", "Town04"],
            "val": ["Town05"],
            "test": ["Town10HD"],
        },
    )[split]
    port = int(
        os.environ.get("W3D_CARLA_PORT", cfg.get("port", 2000))
    )  # set by containers/entry.sh
    client = carla.Client(cfg.get("host", "127.0.0.1"), port)
    client.set_timeout(120.0)
    for i in range(n):
        ep = f"carla_{split}_{seed}_{i:05d}"
        if not (out_dir / f"{ep}.npz").exists():
            # one generator per episode: a resumed collection (the simulator segfaults now and
            # then; containers/entry.sh restarts it) draws exactly what an unbroken one would
            rng = np.random.default_rng([seed, zlib.crc32(split.encode()), i])
            save_npz(build_trajectory(client, towns[i % len(towns)], cfg, rng, ep), out_dir)
