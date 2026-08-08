# Perception-to-Action (Phase 1 done; Phase 2 not built)

MuJoCo Franka pick-and-place: **camera image → learned pose estimator → classical
IK / waypoint controller**. Phase 1 is complete with scripts, tests, and metrics
under `results/`. A learned control policy (Phase 2) is **scoped only** in
[`PHASE_2.md`](PHASE_2.md) — not implemented.

## Status

| Phase | Status |
|---|---|
| Phase 1 — vision → IK | **Done** |
| Phase 2 — pose-conditioned / image RL vs IK | **Not built** (see `PHASE_2.md`) |

## Phase 1 pipeline

```text
RGB observation → PoseNet (class + position + yaw)
               → IK waypoint state machine
               → joint targets / gripper
```

Artifacts live in `src/p2a/` (sim, vision, control, eval). Entry points:

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
# dataset / train / eval / e2e / noise / failure — see scripts/
```

## Cited results (from `results/`, not invented)

Source files: `vision_eval.json`, `ik_eval.json`, `e2e.json`,
`noise_ablation.json`, `failure_characterization.json`.

| Eval | Highlight |
|---|---|
| Vision (test, n=720) | Class accuracy **1.0**; overall mean position error **~2.46 mm** (p95 ~5.17 mm) |
| IK (200 targets) | Convergence rate **1.0**; mean executed position error **~1.08 mm** |
| E2E learned estimator (100 trials, seed 0) | Success **0.97** at 5 cm and 2.5 cm place tolerance (95% CI ~0.92–0.99); failures: 2 drop, 1 place_miss |
| Noise ablation (50 trials/level, oracle pose + noise) | Clean **1.00** → low **0.86** → medium **0.42** → high **0.16** (@5 cm). Dominant failure under noise: **grasp_miss** |
| Failure grid (object × noise) | Sphere fragile even at low noise (~0.44 @5 cm); cube/cylinder hold longer; high noise collapses all objects (~0.12–0.20) |

Exact CIs and per-object breakdowns are in the JSON files above.

## Phase 2 (scoped, not built)

Recommended first attempt: **pose-conditioned residual policy on top of IK**,
evaluated on the same object×noise grid with CIs. Kill rule: if residual
does not beat classical under medium noise within ~1 GPU-week, publish the
negative result and stop — do not jump to image-end-to-end RL. Full scope:
[`PHASE_2.md`](PHASE_2.md).
