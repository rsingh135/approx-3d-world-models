"""PERSIST's run_inference with the recorded voxel map at every frame (oracle-map test).

PERSIST rolls out by generating the next voxel frame, then the next image from it; the recorded map
is used only for frame 0. Here every generated voxel frame is replaced by the encoded recorded one,
so the image model always sees the true 3D state. If the out-and-back return leg then matches the
outgoing leg, the image model does use the map as memory and the loss comes from map drift; if not,
the image model ignores the map.

Same CLI as scripts.run_inference; run with cwd = third_party/PERSIST (stages._rollout does this when
`eval.oracle_voxels` is set). Upstream PERSIST is a submodule we do not fork, so this wraps it.
"""

from __future__ import annotations

import tyro
from loguru import logger
from pipelines.pipeline import VoxelFirstPipeline

from scripts import run_inference as RI

_build_context = RI.build_context
_call = VoxelFirstPipeline.__call__


def build_context(batch, num_frames, use_camera_gt, include_initial_voxel_frame):
    ctx = _build_context(batch, num_frames, use_camera_gt, include_initial_voxel_frame)
    ctx["voxel_oracle"] = batch["voxel_classes"][:, :num_frames]  # (B, T, X, Y, Z) class ids
    return ctx


def _oracle_frame(pipe, oracle, model, global_ts):
    """Encoded recorded voxel frame `global_ts` when `model` is the voxel denoiser, else None."""
    if model is not pipe.voxel_denoiser or global_ts < 1:
        return None
    assert global_ts < oracle.shape[1], (
        f"no recorded voxel frame {global_ts} (have {oracle.shape[1]})"
    )
    return pipe.encode_voxels(oracle[:, global_ts : global_ts + 1]), None


def __call__(self, context, *args, **kwargs):
    recorded = context.pop("voxel_oracle")
    plain, kv = self.denoise_one_frame, self.denoise_one_frame_kv_cache

    # staticmethods on the class: instance attributes shadow them for this call only
    used = [0]

    def oracle(model, global_ts):
        hit = _oracle_frame(self, recorded, model, global_ts)
        used[0] += hit is not None
        return hit

    def denoise_one_frame(model, sampler, cond, global_ts, **kw):
        hit = oracle(model, global_ts)
        return hit if hit is not None else plain(model, sampler, cond, global_ts, **kw)

    def denoise_one_frame_kv_cache(model, sampler, cond, global_ts, x_shape, **kw):
        hit = oracle(model, global_ts)
        return hit if hit is not None else kv(model, sampler, cond, global_ts, x_shape, **kw)

    self.denoise_one_frame, self.denoise_one_frame_kv_cache = (
        denoise_one_frame,
        denoise_one_frame_kv_cache,
    )
    try:
        out = _call(self, context, *args, **kwargs)
        num_frames = args[0] if args else kwargs["num_frames"]
        # every generated voxel frame (1..num_frames-1) must have been replaced
        assert used[0] == num_frames - 1, (
            f"oracle replaced {used[0]} of {num_frames - 1} voxel frames"
        )
        logger.info(f"oracle map: replaced {used[0]} generated voxel frames with recorded ones")
        return out
    finally:
        del self.denoise_one_frame, self.denoise_one_frame_kv_cache


RI.build_context = build_context
VoxelFirstPipeline.__call__ = __call__

if __name__ == "__main__":
    RI.main(tyro.cli(RI.Args))
