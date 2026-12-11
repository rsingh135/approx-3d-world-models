"""CARLA fit probe: does PERSIST's map window and pixel VAE suit driving footage?

    python scripts/carla_probe.py --carla <episodes dir> [<dir> ...] --luanti <episodes dir> [--frames 96]

Prints one JSON object:
- `coverage`: per CARLA dir, the mean fraction of front-camera depth points (<= max_depth) inside
  each camera-centred map window (envs/carla.py WINDOWS) and the mean path length.
- `pixel_vae`: PSNR / SSIM / LPIPS of PERSIST-team's pixel VAE reconstructing frames from each
  dir (encode -> posterior mean -> decode, the latents PERSIST trains on). The Luanti numbers are
  the reference: the VAE was trained on that domain, so a large CARLA drop means the pixel side
  needs its own VAE before any CARLA training run means anything.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from w3d import pixel_vae as PV
from w3d.envs.base import iter_dir

H, W = 360, 640  # the pixel VAE's published input size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--carla", nargs="+", type=Path, required=True)
    ap.add_argument("--luanti", nargs="+", type=Path, default=[])
    ap.add_argument("--frames", type=int, default=96)
    ap.add_argument("--vae", type=Path, help="pixel VAE weights (default: PERSIST-team's)")
    a = ap.parse_args()

    out: dict = {"coverage": {}, "pixel_vae": {}}
    for d in a.carla:
        metas = [tr.meta for tr in iter_dir(d)]
        cov = {
            k: float(np.mean([m["window_coverage"][k] for m in metas]))
            for k in metas[0]["window_coverage"]
        }
        out["coverage"][d.name] = {
            **cov,
            "path_length_m": float(np.mean([m["path_length_m"] for m in metas])),
            "episodes": len(metas),
        }

    import lpips

    lp = lpips.LPIPS(net="alex", verbose=False).cuda()
    vae = PV.load(a.vae or PV.published_path())
    for env, dirs in (("carla", a.carla), ("luanti", a.luanti)):
        for d in dirs:
            out["pixel_vae"][f"{env}/{d.name}"] = PV.recon_scores(
                vae, PV.sample_frames(d, a.frames), lp, (H, W)
            )
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
