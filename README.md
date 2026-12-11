# Approximate 3D state for action-conditioned world models

Code for the Princeton COS 398 independent-work report *Can World Models Build Their 3D Memory
from Video?* (Ranveer Singh, adviser Felix Heide, Fall 2026).

[PERSIST](https://github.com/francelico/PERSIST) gives a video world model a persistent 3D voxel
map, but trains it on exact maps read from a game engine. This repo keeps PERSIST's architecture
and training budget fixed and replaces that map with maps built from video, one approximation at
a time:

| Variation | Depth | Camera pose |
|---|---|---|
| Exact engine map | engine | true |
| True depth + pose | true | true |
| Estimated depth | Depth Anything 3 | true |
| Fully estimated | Depth Anything 3 or LoopMap (VGGT-Ω) | estimated |
| No map | none | none |

Environments: **Luanti** (PERSIST's block game), **CARLA 0.9.15** (driving simulator) and
**GTA V** (recorded drives from the TeFS dataset). Every environment is converted to one common
trajectory format, so the map building, export, training and evaluation stages are shared.

Main findings: a map built from true depth and pose matches the exact engine map in Luanti; in
GTA V a fully estimated LoopMap map matches the true depth-and-pose map and beats the no-map
baseline at long horizons; in CARLA the map did not help. See the report for details.

The research plan, label ladder and metrics are in [RESEARCH.md](RESEARCH.md). Experiments were
run with [OpenResearch](https://github.com/alphaXiv/OpenResearch) (`orx`).

## Layout

| Path | Contents |
|---|---|
| `run.sh` | Fixed orx run command for every node: `bash run.sh` |
| `experiment.yaml` | Per-node knobs: stage(s), env, label variant, train/eval settings |
| `src/w3d/envs/` | Environment adapters that produce one common trajectory schema (`schema.py`) |
| `src/w3d/labels/` | Depth/pose estimators (GT, noisy GT, DA3, VGGT-Ω, LoopMap); DINOv2 semantics; label variants V0–V5 |
| `src/w3d/label_eval/` | Label quality vs GT: surface F@τ, coverage, depth AbsRel, pose ATE |
| `src/w3d/eval/` | Rollout metrics: fidelity, revisit memory-decay, geometric consistency |
| `src/w3d/persist_export.py` | Writes any env × variant as a PERSIST-format dataset, so PERSIST trains unmodified |
| `third_party/PERSIST` | Pinned upstream, a git submodule (pin also in `slurm/versions.env`) |
| `slurm/` | Princeton cluster setup and environment |
| `containers/` | Apptainer images for the simulators |

## Local development (CPU)

```sh
git submodule update --init
uv sync
uv run pytest            # unit + end-to-end smoke on the synthetic env
bash run.sh              # runs experiment.yaml (default: synthetic smoke)
```

For the real-data Luanti convention test:

1. Download `PERSIST-team/persist-eval-sample` (the root files plus `level_001/`).
2. Set `PERSIST_SAMPLE_LEVEL=<dir>` and run the tests again.

## Cluster (Princeton, Slurm)

1. On a login node (has internet): `bash slurm/setup_env.sh --images`. This builds a venv and
   pinned sources under `$W3D_ROOT` (`/scratch/gpfs/$USER/w3d` on Della, `/scratch/network/$USER/w3d` on Adroit), downloads the weights, and builds the
   simulator images. The VGGT-Ω weights are gated: request access on Hugging Face and run
   `huggingface-cli login` first.
2. Data that needs a licence or manual download:
   - GTA V: the TeFS recordings (https://github.com/ostadabbas/Temporal-controlled-Frame-Swap-GTAV-TeFS-),
     research use only; not redistributed here. See `src/w3d/envs/gta.py` for the expected layout.
   - HM3D (Habitat): place under `$W3D_ROOT/data/hm3d` (adapter written, not used in the report).
   - ScanNet++: convert to the `posed_dir` layout described in `src/w3d/envs/realvideo.py`.
3. Configure OpenResearch locally:
   ```sh
   orx compute configure slurm --host <ssh-alias> --partition <gpu-partition> --account <account> --time-limit 24h
   orx compute connect slurm --host <ssh-alias>
   orx compute test slurm
   ```
4. In the orx dashboard, import this repo, then set the run command:
   `orx project edit <pid> --run-command 'bash run.sh'`.

## Third-party code, data and weights

- PERSIST is included as a git submodule under its own MIT licence.
- TeFS (GTA V) data is research use only and is not included.
- Depth Anything 3, VGGT-Ω and LoopMap weights are downloaded from their authors; the VGGT-Ω /
  LoopMap weights are gated and released under a non-commercial licence.

## AI assistance

I used Claude Code throughout this project to help write and run experiment code, manage cloud
compute, generate figures, and debug errors.

## Licence

MIT; see [LICENSE](LICENSE).

