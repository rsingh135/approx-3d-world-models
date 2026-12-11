"""`w3d run [experiment.yaml]` — the single entrypoint run.sh calls on every orx node."""

from __future__ import annotations

import argparse
import sys
import traceback

from w3d import config
from w3d.summary import Summary


def run(path: str, only: list[str] | None = None) -> int:
    cfg = config.load(path)
    if only:
        cfg["stages"] = only
    from w3d.stages import RUNNERS, release_gpu

    S = Summary(cfg)
    try:
        for stage in cfg["stages"]:
            print(f"[w3d] === stage {stage} ===", flush=True)
            RUNNERS[stage](cfg, S)
            release_gpu()  # label backends must not hold GPU memory while the trainers run
    except Exception as e:  # report failure in the evidence block, then fail the run
        traceback.print_exc()
        S.emit("failed", f"{type(e).__name__}: {e}")
        return 1
    S.emit("ok")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="w3d")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the stages in experiment.yaml")
    r.add_argument("config", nargs="?", default="experiment.yaml")
    r.add_argument("--only", help="comma-separated stages overriding experiment.yaml, e.g. collect")
    sub.add_parser("presets", help="print label variant presets")
    a = ap.parse_args(argv)
    if a.cmd == "presets":
        import json

        from w3d.labels.variants import PRESETS, resolve

        print(json.dumps({k: resolve(k) for k in PRESETS}, indent=1))
        return 0
    only = a.only.split(",") if a.only else None
    if only and (bad := [x for x in only if x not in config.STAGES]):
        ap.error(f"unknown stage(s) {bad}; valid: {config.STAGES}")
    return run(a.config, only)


if __name__ == "__main__":
    sys.exit(main())
