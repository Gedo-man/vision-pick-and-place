# Perception-to-action

This README consolidates the project README, dossier, phase 2 plan, and supporting notes into one authoritative document.

## Project goal
Build a real perception-to-action manipulation pipeline for a simulated Franka Panda pick-and-place task using vision-based pose estimation and classical inverse kinematics.

## Real use case
This is a real robotics task in simulation: perception identifies object pose, a control layer converts the estimate into motion, and the robot performs grasp and placement under varying noise conditions.

## Current status
Implemented and measured:
- real MuJoCo simulation environment
- pose-estimation network
- classical IK controller
- end-to-end pick-and-place pipeline
- noise ablation and failure characterization
- saved results in `results/`

Not yet implemented:
- learned residual policy (Phase 2)
- image-conditioned end-to-end RL
- hardware deployment claims

## System architecture
```text
RGB observation -> PoseNet (class + position + yaw)
                -> IK waypoint state machine
                -> joint targets / gripper control
```

## Project structure
- `src/p2a/` — sim, vision, control, and evaluation logic
- `configs/default.yaml` — scene and task parameters
- `scripts/` — dataset generation, training, and evaluation scripts
- `results/` — saved performance metrics
- `assets/franka_emika_panda/` — robot assets
- `tests/` — unit and behavior checks
- `PHASE_2.md` — the planned learned-control extension

## What is already validated
The project documentation lists the following saved metrics:
- Vision test: n = 720
- class accuracy = 1.0
- mean position error ≈ 2.46 mm
- p95 ≈ 5.17 mm
- IK evaluation: 200 targets, convergence rate = 1.0
- mean executed position error ≈ 1.08 mm
- e2e success ≈ 0.97 at 5 cm and 2.5 cm tolerance
- noise ablation: clean 1.00, low 0.86, medium 0.42, high 0.16 at 5 cm
- failure grid: object-specific brittleness strongly depends on noise and object type

These are real performance numbers tied to result files and trial counts.

## Key caveats from the project dossier
The project makes several important clarifications:
- the CNN is not the system used in the noise sweep; the noise sweep is done by injecting pose noise into the ground-truth pose estimate
- grasp failure is a dominant failure mode under noise
- the pipeline does not include tactile sensing or contact-aware adaptation
- yaw supervision is weak for certain object classes
- `PickPlaceResidualEnv` is not a full manipulation MDP yet
- current e2e performance is based on one seed and one scene distribution

## Phase 2 plan
The next step is not image-conditioned RL. The correct first move is a pose-conditioned residual policy on top of IK.

The plan is to:
1. create a Gymnasium-like environment wrapper around the robot task
2. train a residual controller on top of the classical IK baseline
3. compare it against the same object × noise grid with matched tolerances and seeds
4. save confidence intervals and success metrics in `results/`
5. stop and publish a negative result if the policy does not beat the baseline under medium noise within the designated budget

## Why this project matters
This project has:
- a real simulation task
- real evaluation files
- measured success and failure modes
- a clear baseline and a clear next research question

## Engineering standards for this project
- no end-to-end learning claim without a trained policy and saved results
- no hardware claim without evidence
- compare all new policies to the same baseline, object grid, and tolerance conditions
- save metrics under `results/`
- keep Phase 1 as the benchmark and Phase 2 as a controlled extension

## Setup
```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

## Recommended next milestone
Train and evaluate a pose-conditioned residual policy on top of the classical IK controller and compare it against the current Phase 1 numbers under identical conditions.

## Final assessment
It is grounded in real evaluation and a real manipulation task.
