"""Out-and-back memory test: play a recorded test path forward, then retrace it backwards.

Idea from OctWorld's reversed paths. With a static world and the ground-truth camera fed at
eval, the true frames on the way back are the outgoing frames in reverse, so no new recording
is needed. The return leg is scored two ways at every frame:

- against the truth (did the model draw the place correctly), and
- against the model's own frame at the same pose on the way out (does it remember what it drew).

A model with persistent memory should keep both high however long ago the place was seen; a
model that only remembers recent frames should drift as the gap grows.

Actions are reversed by swapping each key with its opposite (forward/backward, left/right,
turn left/right, look up/down) and dropping keys with no opposite (jump, sneak, dig, place).
"""

from __future__ import annotations

import dataclasses

import numpy as np

from w3d.eval.metrics import psnr, ssim
from w3d.schema import Trajectory

# Craftium/PERSIST multi-hot action bits (third_party/PERSIST/utils/action_util.py, base_actions):
# 0 forward, 1 backward, 2 left, 3 right, 4 jump, 5 aux1, 6 sneak, 7 dig, 8 place, 9 drop,
# 10-18 slot_1..9, 19 mouse x-, 20 mouse x+, 21 mouse y-, 22 mouse y+.
LUANTI = {
    "pairs": [(0, 1), (2, 3), (19, 20), (21, 22)],
    "drop": list(range(4, 19)),
    "world_edits": [7, 8],
}
INVERSES = {"luanti": LUANTI}


def palindrome_index(out_len: int) -> np.ndarray:
    """Frame order 0, 1, ..., n-1, n-2, ..., 0 (2n - 1 frames, the turn frame once)."""
    fwd = np.arange(out_len)
    return np.concatenate([fwd, fwd[-2::-1]])


def reversed_actions(actions: np.ndarray, out_len: int, pairs, drop) -> np.ndarray:
    """Actions for the palindrome path.

    Convention (checked on PERSIST's eval levels by regressing camera motion on the bits): the
    action stored with frame t moves the camera from t to t + 1. On the way back, the frame
    showing f[k] must carry the inverse of a[k - 1], which moved f[k - 1] to f[k]. The last
    frame (f[0]) moves nowhere, so it gets no keys.
    """
    a = np.asarray(actions)
    inv = a.copy()
    for i, j in pairs:
        inv[:, i], inv[:, j] = a[:, j], a[:, i]
    inv[:, list(drop)] = 0
    back = [inv[k - 1] for k in range(out_len - 1, 0, -1)] + [np.zeros_like(a[0])]
    return np.concatenate([a[: out_len - 1], np.stack(back)])


def make(traj: Trajectory, out_len: int, inverse: dict) -> tuple[Trajectory, np.ndarray]:
    """The palindrome version of `traj` and the index into the original frames."""
    if traj.T < out_len:
        raise ValueError(f"{traj.episode_id}: {traj.T} frames, out-and-back needs {out_len}")
    edits = inverse.get("world_edits", [])
    if edits and np.asarray(traj.actions)[:out_len, edits].any():
        # digging or placing changes the world, so the reversed frames would not be the truth
        raise ValueError(f"{traj.episode_id}: the outgoing path edits the world")
    idx = palindrome_index(out_len)

    def take(x):
        return None if x is None else np.asarray(x)[idx]

    new = dataclasses.replace(
        traj,
        episode_id=f"{traj.episode_id}-oab{out_len}",
        rgb=traj.rgb[idx],
        K=traj.K[idx],
        w2c=traj.w2c[idx],
        actions=reversed_actions(traj.actions, out_len, inverse["pairs"], inverse["drop"]),
        depth=take(traj.depth),
        semantics=take(traj.semantics),
        gt_grid=take(traj.gt_grid),
        gt_grid_origin=take(traj.gt_grid_origin),
        meta={**traj.meta, "out_and_back": {"source": traj.episode_id, "out_len": out_len}},
    )
    return new, idx


def scores(
    pred: np.ndarray, gt: np.ndarray, out_len: int, bins=(0, 32, 64, 128, 256), lpips_fn=None
):
    """Return-leg scores binned by frames since the place was last seen.

    Return frame p = out_len - 1 + j shows the same pose as outgoing frame m = out_len - 1 - j;
    the place was last seen 2j frames earlier.
    """
    n = min(len(pred), len(gt), 2 * out_len - 1)
    pairs = [(out_len - 1 + j, out_len - 1 - j) for j in range(1, out_len) if out_len - 1 + j < n]
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        sel = [(p, m) for p, m in pairs if lo <= p - m < hi]
        if not sel:
            continue
        P = np.array([p for p, _ in sel])
        M = np.array([m for _, m in sel])
        row = {
            "gap_lo": lo,
            "gap_hi": hi,
            "n": len(sel),
            "psnr_gt": float(np.mean([psnr(pred[p], gt[p]) for p in P])),
            "psnr_self": float(np.mean([psnr(pred[p], pred[m]) for p, m in sel])),
            "ssim_gt": float(np.mean([ssim(pred[p], gt[p]) for p in P])),
            "ssim_self": float(np.mean([ssim(pred[p], pred[m]) for p, m in sel])),
            # the same frames on the way out, for reference: how good the model was there
            "psnr_out": float(np.mean([psnr(pred[m], gt[m]) for m in M])),
        }
        if lpips_fn is not None:
            row["lpips_gt"] = float(lpips_fn(pred[P], gt[P]).mean())
            row["lpips_self"] = float(lpips_fn(pred[P], pred[M]).mean())
        rows.append(row)
    return rows
