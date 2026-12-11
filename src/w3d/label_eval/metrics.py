"""Quality of pseudo-3D labels against environment GT (Phase B)."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

from w3d.geometry import apply_sim3_to_w2c, rotation_angle_deg, umeyama
from w3d.schema import LabelClasses


def _shift(grid: np.ndarray, src_origin: np.ndarray, dst_origin: np.ndarray, fill) -> np.ndarray:
    """Re-index `grid` (anchored at src_origin) onto a grid of same dims anchored at dst_origin."""
    out = np.full_like(grid, fill)
    d = np.asarray(grid.shape)
    off = src_origin - dst_origin
    lo = np.maximum(off, 0)
    hi = np.minimum(off + d, d)
    if (hi <= lo).any():
        return out
    slo, shi = lo - off, hi - off
    out[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = grid[
        slo[0] : shi[0], slo[1] : shi[1], slo[2] : shi[2]
    ]
    return out


def grid_metrics(
    pred: np.ndarray,
    pred_origin: np.ndarray,
    gt: np.ndarray,
    gt_origin: np.ndarray,
    visible: np.ndarray | None = None,
    tau: float = 1.0,
) -> dict:
    """Occupancy and surface metrics over all timesteps.

    `visible` (same shape as gt): GT voxels ever observed as surfaces (e.g. V2 labels with GT depth).
    Coverage splits recall into visible-surface and occluded parts — the V1 vs V2 axis.

    Occupancy IoU is misleading when GT is mostly solid (Luanti's 48^3 grid is ~44% underground
    rock): scattered noisy points land on "occupied" by chance and IoU *rises* with noise. The
    headline label-quality metric is therefore surface F@tau: precision = predicted occupied
    voxels within `tau` voxels of a GT surface voxel; recall = GT surface voxels (visible ones,
    if `visible` is given) within `tau` of a predicted occupied voxel.
    """
    tp = fp = fn = 0
    sp_hit = sp_n = sr_hit = sr_n = 0
    sem_ok = sem_n = 0
    vis_hit = vis_n = occ_hit = occ_n = 0
    known = 0
    for t in range(len(gt)):
        p = _shift(pred[t], pred_origin[t], gt_origin[t], LabelClasses.UNKNOWN)
        po = p >= LabelClasses.OCC_UNLABELED
        go = gt[t] >= LabelClasses.OCC_UNLABELED
        tp += int((po & go).sum())
        fp += int((po & ~go).sum())
        fn += int((~po & go).sum())
        known += int((p != LabelClasses.UNKNOWN).sum())
        surf = go & ~binary_erosion(go, border_value=1)
        if surf.any():
            d_gt = distance_transform_edt(~surf)
            sp_hit += int((d_gt[po] <= tau).sum())
            sp_n += int(po.sum())
            target = surf if visible is None else surf & (visible[t] >= LabelClasses.OCC_UNLABELED)
            if target.any() and po.any():
                d_pred = distance_transform_edt(~po)
                sr_hit += int((d_pred[target] <= tau).sum())
            sr_n += int(target.sum())
        both = po & go & (p >= LabelClasses.FIRST_SEMANTIC) & (gt[t] >= LabelClasses.FIRST_SEMANTIC)
        sem_ok += int((p[both] == gt[t][both]).sum())
        sem_n += int(both.sum())
        if visible is not None:
            v = (visible[t] >= LabelClasses.OCC_UNLABELED) & go
            vis_hit += int((po & v).sum())
            vis_n += int(v.sum())
            occ_hit += int((po & go & ~v).sum())
            occ_n += int((go & ~v).sum())
    out = {
        "occ_iou": tp / max(tp + fp + fn, 1),
        "occ_precision": tp / max(tp + fp, 1),
        "occ_recall": tp / max(tp + fn, 1),
        "known_fraction": known / max(gt.size, 1),
        "surf_precision": sp_hit / max(sp_n, 1),
        "surf_recall": sr_hit / max(sr_n, 1),
    }
    p_, r_ = out["surf_precision"], out["surf_recall"]
    out["surf_f"] = 2 * p_ * r_ / max(p_ + r_, 1e-12)
    if sem_n:
        out["sem_acc_same_space"] = sem_ok / sem_n
    if visible is not None:
        out["visible_surface_coverage"] = vis_hit / max(vis_n, 1)
        out["occluded_coverage"] = occ_hit / max(occ_n, 1)
    return out


def depth_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """AbsRel and delta<1.25 after resizing pred to gt resolution (nearest)."""
    T, H, W = gt.shape
    h, w = pred.shape[1:]
    yi = np.minimum((np.arange(H) + 0.5) * h / H, h - 1).astype(int)
    xi = np.minimum((np.arange(W) + 0.5) * w / W, w - 1).astype(int)
    p = pred[:, yi][:, :, xi]
    m = (gt > 0) & (p > 0)
    if not m.any():
        return {"depth_absrel": float("nan"), "depth_delta1": float("nan")}
    g, q = gt[m], p[m]
    return {
        "depth_absrel": float(np.mean(np.abs(q - g) / g)),
        "depth_delta1": float(np.mean(np.maximum(q / g, g / q) < 1.25)),
    }


def pose_metrics(pred_w2c: np.ndarray, gt_w2c: np.ndarray) -> dict:
    """ATE (after Sim3 alignment of centres), rotation error, and per-step RPE.

    The rotation error is measured after aligning the two worlds by the camera orientations
    themselves, not by the centre-path Sim3: on a near-straight path (most driving) the centres
    leave the roll about the path axis undetermined, so a few cm of position noise would spin
    the centre alignment and report 40-170 degrees for perfect orientations.
    """

    def centers(w):
        return -np.einsum("tji,tj->ti", w[:, :3, :3], w[:, :3, 3])

    cp, cg = centers(pred_w2c), centers(gt_w2c)
    s, R, t = umeyama(cp, cg, with_scale=True)
    aligned = apply_sim3_to_w2c(pred_w2c, s, R, t)
    ca = centers(aligned)
    ate = float(np.sqrt(np.mean(np.sum((ca - cg) ** 2, -1))))
    # world rotation Rw with Rw @ Rc_pred ~= Rc_gt (c2w rotations), least squares over all frames
    rp = np.transpose(pred_w2c[:, :3, :3], (0, 2, 1))
    rg = np.transpose(gt_w2c[:, :3, :3], (0, 2, 1))
    U, _, Vt = np.linalg.svd(np.einsum("tij,tkj->ik", rg, rp))
    Rw = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    rot = rotation_angle_deg(np.einsum("ij,tjk->tik", Rw, rp), rg)
    # relative rotation between consecutive frames: needs no alignment at all
    rel_p = np.einsum("tji,tjk->tik", rp[:-1], rp[1:])
    rel_g = np.einsum("tji,tjk->tik", rg[:-1], rg[1:])
    rpe_r = float(rotation_angle_deg(rel_p, rel_g).mean()) if len(rp) > 1 else 0.0
    dp = np.diff(ca, axis=0)
    dg = np.diff(cg, axis=0)
    rpe_t = float(np.mean(np.linalg.norm(dp - dg, axis=-1))) if len(dp) else 0.0
    return {
        "pose_ate": ate,
        "pose_rot_err_deg": float(rot.mean()),
        "pose_rpe_rot_deg": rpe_r,
        "pose_rpe_trans": rpe_t,
        "pose_sim3_scale": s,
    }
