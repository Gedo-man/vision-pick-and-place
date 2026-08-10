# Phase 2 (scoped): replacing the IK controller with a learned policy

**Status:** env wrapper started — `PickPlaceResidualEnv` in
`src/p2a/control/phase2_env.py` (Gymnasium, residual-on-IK, one RL step =
one Phase-1 `run_episode`). Training loop / policy eval table not built yet.

This document scopes what swapping the classical controller for a learned
policy would involve. Phase 1 deliberately keeps control classical so that
the perception-to-action interface, the evaluation harness, and the failure
taxonomy exist and are trusted *before* any learning is added on the control
side.

## What would change (and what would not)

```
Phase 1:  image -> PoseNet -> (pos, yaw, class) -> IK waypoint state machine -> joint targets
Phase 2:  image -> PoseNet -> (pos, yaw, class) -> learned policy             -> joint targets
                                                   (or end-to-end: image -> policy)
```

Kept as-is: the MuJoCo scene, the pose estimator, the episode runner, success
definitions, the noise-ablation and failure-characterization harnesses. These
become the *baseline and evaluation infrastructure* for the learned policy —
the classical pipeline's numbers in `results/` are the bar a policy has to
beat, especially in the degraded-perception regimes where scripted grasping
is brittle.

## Two candidate designs, in order of recommended attempt

1. **Pose-conditioned policy (recommended first).** Observation: estimated
   object pose + proprioception (joint angles, gripper state); action: delta
   end-effector pose or joint velocities. Train with SAC or PPO plus dense
   shaped reward (reach, lift, place terms — the standard Fetch-style
   staged reward), or with HER on sparse reward. This isolates "learning
   control" from "learning perception" and trains in hours on the 4070 since
   observations are low-dimensional and rendering is not in the loop.
2. **Image-conditioned policy (harder, later).** Behavior cloning from the
   Phase 1 scripted controller as the demonstrator (DAgger-style corrections
   optional), then optional RL fine-tuning. Rendering in the training loop is
   the compute bottleneck; on an 8GB card this means small image encoders
   (the existing ResNet18 or smaller) and frame stacking kept minimal.

## Concrete work items

- Gymnasium-style env wrapper around `PickPlaceSim` (observation/action
  spaces, reward, termination) — **started** (`PickPlaceResidualEnv`, bandit /
  sparse episodic MDP: residual xyz clipped ±3 cm on the pose estimate, then
  classical `run_episode`). Remaining: denser multi-step MDP if needed, SB3/CleanRL train loop.
- Action-space decision: joint-space deltas vs task-space deltas + the
  existing IK as a low-level layer (residual-on-IK is a strong, publishable
  baseline and the lowest-risk option).
- Reward shaping and its ablation (this is where most of the time goes).
- Domain randomization schedule for robustness comparisons against Phase 1.
- Training infra: vectorized envs (MuJoCo threading), SB3 or CleanRL;
  checkpoint/eval loop reusing `p2a.eval`.
- Honest comparison table: learned policy vs classical IK under the same
  noise levels, zones, and objects as `results/failure_characterization.json`.

## Rough scope

With the Phase 1 infrastructure in place: ~1 week for design 1 to a trained,
evaluated policy; 2–3+ weeks for design 2 depending on how much BC data and
tuning the image policy needs. Both fit the 8GB VRAM budget; design 2 needs
care with batch size and encoder size if RL fine-tuning renders in the loop.

## Why RL was not added in Phase 1

The failure modes that dominate Phase 1 (grasp misses under pose noise near
the gripper's tolerance envelope) are exactly the ones a learned policy is
supposed to fix — but demonstrating that requires the controlled baseline
numbers Phase 1 produces. Adding RL before the baseline exists would have
produced "trained a policy" instead of "beat classical control by X% under
condition Y."
