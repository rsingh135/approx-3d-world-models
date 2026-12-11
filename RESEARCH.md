# Research charter: approximate 3D state for world models, across environments

This charter is for the research agents (Claude Code via OpenResearch `orx`) and the human lead.
Read it before creating or running any experiment node. It widens the original single-environment
proposal to several environments.

## 1. Question

PERSIST (Garcin et al., ICML 2026; `third_party/PERSIST`) gets better spatial memory, geometric
consistency and long-horizon stability by modelling a persistent 3D world state. It trains on
**exact** engine voxels. The questions are:

1. **Retention.** How much of PERSIST's advantage remains when the 3D supervision is *estimated
   from video* (depth/pose from Depth Anything 3 or VGGT-Ω, semantics from DINOv2) instead of
   coming from the engine?
2. **Attribution.** Which source of approximation costs the most: semantics, occluded geometry,
   depth error, or pose error?
3. **Generality (the widened scope).** Do the answers to 1 and 2 hold across environments with
   different statistics? The environments cover voxel games, photoreal indoor navigation, and
   outdoor driving with dynamic actors. A further test is whether label quality *predicts*
   world-model quality the same way in every environment.

**Headline result**, reported per environment and variant: the **retained fraction** of V0's gain
on revisit memory.

    retained = (metric_Vk - metric_no3d) / (metric_V0 - metric_no3d)

- The metric is revisit `psnr_self`/`lpips_self` at gap ≥ 64, from the `eval/memory_decay` curve.
- `no3d` is a pixel-history baseline with matched compute. `eval.metrics.retained_fraction`
  computes this.

## 2. Label ladder (`label:` in experiment.yaml; `w3d presets` prints the full specs)

| Variant | Geometry | Depth | Pose | Semantics | What the step from the previous rung isolates |
|---|---|---|---|---|---|
| V0 | engine grid (complete) | – | GT | engine, every voxel | PERSIST baseline |
| V1 | engine grid (complete) | GT | GT | DINOv2 codebook, observed voxels only | semantics |
| V2 | fused visible surfaces | GT | GT | DINOv2 | occluded geometry |
| V3 | fused | DA3 | GT | DINOv2 | depth error |
| V4 | fused | DA3 | estimated | DINOv2 | pose error |
| V5 | V4 with non-causal fusion over the whole offline trajectory | | | | does more aggregation recover the loss? |
| no3d | none: every voxel UNKNOWN | – | GT | none | the matched-compute pixel-history baseline: PERSIST's architecture and training budget with a constant voxel state, so the rasterised conditioning carries nothing |

Scale on the GT-pose rungs (V1–V3): knowing the poses fixes the metric scale, so estimated
depth is rescaled to the known camera path (per chunk, then globally; `estimators.path_scale`).
Estimators' own "metric" scale is unreliable in synthetic worlds (DA3 was 0.5× on one Luanti
level and 1.5× on another). V4 keeps the estimator's scale: scale error is part of pose error.

GT depth for voxel-grid environments is rendered from the grid (`synthetic.raycast`, exact
traversal). The camera's own voxel is transparent, since a player inside water or plants sees
through them. `envs.<env>.gt_depth_version` is part of the episode cache key; bump it when the
render changes.

Variants can be extended without new code:
- **Dose-response sweeps:** `depth: {backend: gt_noise, depth_rel_std: …, pose_trans_std: …}`.
- **Estimator choice:** `depth: {backend: vggt_omega}`.
- **Geometry-only control:** `semantics: none`.
- **Fusion window:** `fusion: {past, future, stride, carve}`.

Labels use PERSIST's class-id format, so the PERSIST architecture stays unchanged across rungs:

| Class id | Meaning |
|---|---|
| 0 | FREE |
| 1 | UNKNOWN (never observed) |
| 2 | OCCUPIED, unlabelled |
| 3+ | semantic class (engine class, or DINOv2 k-means cluster) |

## 3. Environments

| env | Role | GT 3D | Status |
|---|---|---|---|
| `luanti` | Anchor. Direct comparison to PERSIST's published numbers. | Exact 48³ voxels | Conventions verified on `PERSIST-team/persist-eval-sample` (see §7) |
| `habitat` | Photoreal indoor scenes, many revisits | Mesh voxelisation; semantics only where observed | Adapter written, **not yet run** |
| `carla` | Outdoor, large scale, dynamic actors, continuous control | Fusion of a multi-camera rig: near-complete, smears dynamic actors | Adapter written, **not yet run** |
| `realvideo` | Transfer evaluation only (ScanNet++ / RE10K) | ScanNet++ mesh or none | Loader written; data access gated |
| `synthetic` | CPU tests and smoke | Exact | Tested |

Before any Phase B/C node uses an environment, its smoke node must pass. Smoke checks that V2
labels from GT depth land on GT-occupied voxels (`smoke/v2_gt_occ_precision ≥ 0.9`) and that
surface precision falls monotonically as injected depth noise grows.

## 4. Phases and the seeded tree

```
smoke-synthetic                         (CPU; pipeline check)
├─ A0 smoke-luanti / smoke-habitat / smoke-carla        (one per env; convention gates)
├─ A  luanti-V0-pretrained-eval        (PERSIST-team checkpoints; reproduce paper numbers)
│   └─ A2 luanti-V0-retrain            (our budget; the fair V0 for the ladder; + no3d baseline)
│       └─ C-luanti V1 → V2 → V3 → V4 (→ V5)   (stacked: each child changes one rung)
├─ B  label bake-off per env           (label_eval only: DA3 vs VGGT-Ω vs gt_noise sweep)
├─ C-habitat, C-carla                  (same ladder; V0 = env GT grid)
└─ D  transfer + cross-env analysis    (realvideo eval; retention table; label-quality→WM regression)
```

Each stage is cached by a content hash. A child node reruns only what its change touches:
- changing `label` reuses the episodes;
- changing `train` reuses the labels.

Typical stage lists:
- B: `[collect, labels, label_eval]`
- C: `[labels, label_eval, export, train, eval]`

## 5. Evidence contract

Every run ends with a `=== W3D SUMMARY === … === END W3D SUMMARY ===` JSON block (see
`src/w3d/summary.py`). Read only that block. Its keys are flat `<stage>/<metric>`.

| Stage | Headline keys |
|---|---|
| label_eval | `surf_f`, `surf_precision`, `surf_recall`, `visible_surface_coverage`, `occluded_coverage`, `depth_absrel`, `depth_delta1`, `pose_ate`, `pose_rot_err_deg` |
| eval | `psnr@h`, `ssim@h`, `lpips@h` (mean over the first h rollout frames; frame 0 is the given context frame, so quote frames 1..h in the report), `memory_decay` (list of bins with `psnr_gt`/`lpips_gt` (accuracy) and `psnr_self`/`lpips_self` (memory)), `geo_depth_absrel`, `geo_pose_ate`, `per_level` (every metric per test episode, for paired tests), `ckpt<step>/...` (same keys for an intermediate checkpoint) |

Do **not** use `occ_iou` as a headline. Luanti's grid is about 44% solid underground, so noisy
labels can raise IoU by chance. Use `surf_f`.

Geometric consistency in `eval` uses a 3D model **different** from the one that made the labels:
labels use DA3, so eval uses VGGT-Ω.

## 6. Rules

These come on top of the orx skill rules: fixed run command `bash run.sh`; vary code or
`experiment.yaml`, not the command; one factor per child.

1. Within an environment, keep the architecture, training steps, batch size and GPU type fixed
   across V0–V5. Only `label` changes. This includes the camera conditioning and grid placement
   written to the training export: every rung uses the GT cameras (`cameras: gt`, the default), so
   on the estimated-pose rungs pose error appears as misplaced voxels, not as moved cameras. The
   estimator's gauge (one global Sim3) is removed against the GT path first (`pose_align: sim3`,
   part of the V4/V5 presets); relative pose error and scale drift stay. A rung trained and
   evaluated on the estimator's own cameras is a separate variant (`cameras: est`).
2. Use at least 3 seeds for any number that goes into the retention table. Give the seed spread
   whenever you claim an ordering. `seed` varies training only (init, data order); the data split
   and the DINOv2 codebook follow `data.seed`, so every seed trains on identical labels.
2b. Convergence check: evaluate the 10k-step checkpoint as well as the final one
   (`eval.checkpoint_steps: [10000]`). A2 showed the denoisers' validation loss still moving at
   20k steps on 46 training levels, so the final checkpoint is the pre-registered headline and
   the 10k point shows whether the ordering of rungs depends on the budget. Never pick the
   checkpoint by its test score.
3. Never tune on test episodes. `label_eval` uses `val`; `eval` uses `test`.
4. The PERSIST pixel VAE never sees 3D labels. Reuse the pretrained one (`pretrained: true`)
   in every variant.
5. Record every deviation from PERSIST's published training config in the node description
   (`orx exp desc`).
6. Slurm flavors:
   - collect/labels: CPU, or 1 GPU when DA3/VGGT-Ω/DINOv2 are used;
   - train: as A2 decides, then fixed for the rest of the tree;
   - eval: 1 GPU.

## 7. Known integration work (for Phase A0/A; do these before ladder runs)

**Verified locally (2026-09-30):**
- Luanti camera conventions: rendered-depth sky vs RGB sky IoU is 0.72; a flipped-camera control
  gives 0.03.
- Our exporter reproduces PERSIST's `cam_pos`, `cam_pos_local`, `extrinsics_*`, `intrinsics` and
  `fov` exactly (`tests/test_pipeline.py::test_export_camera_fields_match_persist`).
- PERSIST's `MinetestVoxel` and `MinetestVoxelActionVCenterEpisode` load our export.

**Still open:**
- [x] `train.components.*.args`: architecture flags are generated from the pipeline folder's
      `model_configs.py` by `w3d.persist_train` (class count, grid, actions, frame size from the
      export); node args only set steps / batch sizes.
- [ ] Check that `MinetestLatentCameraActionEval` / `run_inference` accept our test export
      (latent flags, `validation_set`).
- [ ] UNKNOWN voxels: decide how PERSIST's voxel rasteriser and VAE should treat class 1.
      Options: train as its own class (default), mask in the loss, or merge into FREE. This is a
      hypothesis node, not a silent choice.
- [ ] Non-Luanti action spaces: habitat has 3 one-hot bits; carla has 11 bits
      (7 + 3 one-hot + 1 brake bit). Check PERSIST's action embedder width config.
- [x] `no3d` pixel-history baseline: the `no3d` label preset (all voxels UNKNOWN) trained with the
      same train config as V0. Same architecture, data and steps; the voxel state is constant, so
      the pixel denoiser can only use pixel history. Latent std of 0 is floored to 1
      (`persist_train.floor_latent_std`).
- [ ] FVD is not implemented. Add it with a pinned I3D checkpoint if the proposal's FVD claim is
      kept.
- [ ] Habitat/CARLA adapters: first real run happens in their smoke nodes. Expect API fixes
      (habitat-sim 0.3.3, CARLA 0.9.15).

## 8. Stop and escalate

- orx defaults: stop after about 3 consecutive failed or regressed runs; stop after 2 runs on one
  node that answer nothing.
- Convention gate fails (smoke) → fix the adapter. Never relax the threshold.
- V4 label `surf_f` < 0.3 in an environment → follow the proposal's fallback: compare V1–V3 only
  in that environment and report why V4 failed (depth or pose; use the `pose_ate` and
  `depth_absrel` split). Luanti hit this (surf_f median 0.22, 2026-10): V3 is the last valid
  rung there. V4 is still trained once per environment as the explicit below-threshold point of
  the label-quality → retention plot, labelled as such, never as a headline rung.
- Escalate to the human before:
  - spending more than the phase GPU budget;
  - changing the evaluation protocol;
  - adding an environment.

| Phase | GPU-hour budget (edit as allocation allows) |
|---|---|
| A0 | 10 |
| A | 50 |
| A2 | 300 |
| B | 100 / env |
| C | 300 / env / rung |
| D | 100 |

## 9. Deliverables (orx artifacts)

- Per-phase report:
  - Phase A: does our evaluation reproduce PERSIST?
  - Phase B: label quality per estimator and environment.
  - Phase C: ladder results.
- Memory-decay figures: metric vs steps since last seen, one line per variant, one panel per
  environment.
- Retention table (env × variant, mean ± std over seeds) and the attribution chart
  (V0→V1→…→V4 drops).
- Label-quality vs world-model-quality scatter across all nodes (`surf_f` vs retained fraction),
  coloured by environment.
