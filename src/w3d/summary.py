"""The evidence contract with the orx agent: one machine-readable block at the end of stdout.

    === W3D SUMMARY ===
    {"name": ..., "env": ..., "stages": [...], "status": "ok", "metrics": {...}, "artifacts": {...}}
    === END W3D SUMMARY ===

Agents parse only this block; everything else in the log is diagnostics. Metrics keys are flat
`<stage>/<metric>` strings; RESEARCH.md lists the headline keys.
"""

from __future__ import annotations

import json
import math
import sys

BEGIN, END = "=== W3D SUMMARY ===", "=== END W3D SUMMARY ==="


class Summary:
    def __init__(self, cfg: dict):
        self.data = {
            "name": cfg["name"],
            "env": cfg["env"],
            "stages": cfg["stages"],
            "seed": cfg["seed"],
            "label": cfg.get("label"),
            "status": "running",
            "metrics": {},
            "artifacts": {},
            "notes": [],
            "provenance": provenance(),
        }

    def metric(self, stage: str, values: dict) -> None:
        for k, v in values.items():
            self.data["metrics"][f"{stage}/{k}"] = _clean(v)

    def artifact(self, name: str, path) -> None:
        self.data["artifacts"][name] = str(path)

    def note(self, msg: str) -> None:
        self.data["notes"].append(msg)

    def emit(self, status: str, error: str | None = None) -> None:
        self.data["status"] = status
        if error:
            self.data["error"] = error
        sys.stdout.flush()
        print(BEGIN)
        print(json.dumps(self.data, indent=1, sort_keys=True))
        print(END, flush=True)


def provenance() -> dict:
    """What a reader needs to rerun this exact run: code, upstream pins, framework, hardware."""
    import platform
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    out: dict = {"python": platform.python_version(), "host": platform.node()}
    try:
        out["git_sha"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        out["git_dirty"] = bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        out["git_sha"] = None
    pins = root / "slurm" / "versions.env"
    if pins.exists():
        for line in pins.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                if k.endswith(("_COMMIT", "_TAG")):
                    out[k.lower()] = v.strip()
    try:
        import torch

        out["torch"] = torch.__version__
        out["cuda"] = torch.version.cuda
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # torch absent on CPU-only hosts; not an error for the summary
        out["torch"] = None
    return out


def _clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_clean(x) for x in v]
    if hasattr(v, "item"):
        return _clean(v.item())
    return v


def parse(log_text: str) -> dict:
    """Extract the last summary block from a run log (used by `w3d report` and tests)."""
    end = log_text.rfind(END)
    start = log_text.rfind(BEGIN, 0, end)
    if start < 0 or end < 0:
        raise ValueError("no W3D SUMMARY block in log")
    return json.loads(log_text[start + len(BEGIN) : end])
