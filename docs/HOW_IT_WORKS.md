# How it works

This guide follows one episode from start to finish, then explains each library and module it touches.

## One episode, end to end

```text
1. sim.reset()                 arm to home pose, one object at a random x, y, yaw, a green target disc
2. estimator.estimate(sim)     PoseEstimate(pos, yaw, obj_class) ← the only object info the controller gets
3. run_episode() waypoints     pre_grasp → descend → close → lift → transfer → lower → open → retreat
   each waypoint:              IK solve → smooth joint interpolation → MuJoCo steps
4. checks after lift/transfer  did the object rise? if not: grasp_miss or drop
5. score                       distance from object to target vs 5 cm and 2.5 cm, using ground truth
```

Code: `run_episode` in `src/vision_pick_place/control/pick_place.py`.

## The libraries

| Library | Role here |
| --- | --- |
| **MuJoCo** | Physics engine and renderer. Simulates the arm, gripper contacts and objects; draws the camera images. |
| **MuJoCo Menagerie Panda** | The robot model (meshes, joints, motors), copied into `assets/franka_emika_panda/`. |
| **NumPy** | All IK and evaluation maths. |
| **PyTorch + torchvision** | The ResNet-18 pose network and its training loop. |
| **Gymnasium** | Standard RL environment interface, used only by the unused residual environment. |
| **PyYAML** | Loads `configs/default.yaml`, the single place for every number. |
| **imageio, imageio-ffmpeg, Pillow** | Save images, demo videos and filmstrips. |

## MuJoCo in 60 seconds

MuJoCo reads an XML file (MJCF) that lists bodies, joints, motors (actuators), cameras, lights and contact geometry. In this project that file is `assets/franka_emika_panda/pick_place_scene.xml`, which includes `panda_pick_place.xml` (the arm plus a `tcp` site between the fingertips) and adds the table, the three objects, the target marker and two cameras.

Two objects hold everything:

- `MjModel`: the compiled, fixed description (masses, joint limits, camera positions). Built once.
- `MjData`: the changing state. `qpos` holds joint positions (for a free-floating object: x, y, z plus a 4-number quaternion), `qvel` velocities, `ctrl` motor commands.

Key calls:

- `mj_step(model, data)` advances physics by one timestep (`model.opt.timestep`).
- `mj_forward` recomputes positions, Jacobians and contacts without moving time.
- `mj_name2id` turns a name like `"joint3"` into an index; `jnt_qposadr` gives where that joint lives inside `qpos`.
- `mujoco.Renderer` draws an off-screen image from a named camera. `MUJOCO_GL=egl` (GPU) or `osmesa` (CPU) selects a headless OpenGL backend.

## Simulation wrapper — `src/vision_pick_place/sim/scene.py`

`PickPlaceSim` hides the MuJoCo indexing.

- **One model, three objects.** All objects are in the XML. Each episode one is placed on the table and the other two are parked at x = 1.8 m, out of view.
- **Gravity compensation.** Before every step it sets `qfrc_applied = qfrc_bias` on the arm joints: an extra torque equal to what gravity and Coriolis forces need. The real Panda does this inside its controller; without it the position motors sag about 6 mm.
- **Domain randomization.** `randomize_visuals` jitters light positions, brightness and material colours, so the network learns shape and position rather than one exact look.
- **`step_hook`**: an optional callback after every physics step, used by the demo renderer to grab frames.

## Inverse kinematics — `src/vision_pick_place/control/ik.py`

Inverse kinematics answers: *which seven joint angles put the gripper at this position, pointing straight down, turned to this yaw?* There is no closed-form answer for a 7-joint arm, so it iterates.

Each iteration:

1. **Error.** Forward kinematics gives where the `tcp` site is now. The error is 6 numbers: 3 for position, 3 for orientation (a rotation vector from the current to the target quaternion).
2. **Jacobian.** `mj_jacSite` returns `J` (6×7): how much each joint moves the gripper in each direction.
3. **Damped least squares step.** `dq = Jᵀ (J Jᵀ + λ² I)⁻¹ · error`. The `λ² I` term (λ = 0.05) keeps the step finite near singular poses, where plain inversion would give huge joint moves.
4. **Nullspace posture term.** Seven joints for a six-number task leaves one free direction. `(I − J⁺ J)(q_home − q)` moves along that free direction toward the home posture without disturbing the gripper, which keeps the elbow in a sensible place.
5. **Safety.** Scale the step to at most 0.3 rad per joint; clip to joint limits.

Stop when position error < 1 mm and orientation error < 0.01 rad. It solves on a private `MjData` copy, so solving never moves the live robot. It also reports the Jacobian condition number and manipulability, which measure how close the arm is to a singular pose.

`topdown_quat(yaw)` builds the target orientation: gripper z-axis down, rotated by `yaw` about vertical.

## Grasp controller — `src/vision_pick_place/control/pick_place.py`

- `move_to(pos, yaw)` solves IK, then sends linearly interpolated joint targets at 1.2 rad/s, then holds for 120 steps so the arm settles.
- `set_gripper(open)` commands the finger motor and waits 300 steps (0.6 s).
- **Grasp yaw.** The parallel gripper is symmetric under a half turn, so yaw is wrapped to [0, π). Cylinder and sphere look the same at any yaw, so a fixed π/2 is used.
- **Class-dependent heights.** Grasp and place heights come from the *predicted* class, so a misclassification causes a real failure.
- **Failure labels.** `ik_failure` (no IK solution), `grasp_miss` (object did not rise 3.5 cm after lift), `drop` (lost during transfer), `place_miss` (released too far from target).

## Pose network — `src/vision_pick_place/vision/`

- **Dataset** (`dataset.py`, `scripts/generate_dataset.py`): 6,000 images rendered at 448 px from the fixed observation camera, resized to 224 px, with random object, position, yaw and visuals. Labels come from the simulator. Split 80 / 8 / 12.
- **Model** (`model.py`): ResNet-18 backbone (512 features) and three linear heads:
  - class logits (cube, cylinder, sphere)
  - position x, y, z, normalised to the workspace
  - yaw as (sin, cos), so 359° and 1° are close numbers
- **Loss**: cross-entropy + 10 × SmoothL1(position) + 2 × SmoothL1(yaw). Yaw loss is masked out for the cylinder and sphere, whose yaw cannot be seen.
- **Training** (`train.py`): 25 epochs, batch 64, AdamW with a cosine learning-rate schedule, checkpoint to `results/pose_model.pt` with the normalisation constants.

## Estimators — `src/vision_pick_place/vision/estimator.py`

Three interchangeable classes with one method, `estimate(sim) -> PoseEstimate`:

| Estimator | Source | Used for |
| --- | --- | --- |
| `GroundTruthEstimator` | simulator state | testing control alone |
| `NoisyEstimator` | ground truth + Gaussian noise | the noise ablation |
| `LearnedEstimator` | renders the camera, runs PoseNet | the end-to-end result |

Swapping estimators isolates where a failure comes from: perception or control.

## Evaluation — `src/vision_pick_place/eval/`, `scripts/`

`episodes.py` samples reproducible layouts (object and target at least 12 cm apart). `metrics.py` computes success rates with Wilson 95% confidence intervals. Each `scripts/run_*.py` writes one JSON file to `results/`.

## Unused experiment — `src/vision_pick_place/control/residual_env.py`

`PickPlaceResidualEnv` wraps an episode as a Gymnasium environment. The observation is 14 numbers (estimated position and yaw, arm joints, gripper, target). The action is a correction of up to ±3 cm added to the estimated position. One action runs one full episode, so it is a one-step (bandit-style) problem. No policy has been trained on it yet.

## Configuration — `configs/default.yaml`

Every tunable value: workspace bounds, object heights, controller speeds, IK gains and tolerances, dataset size, training hyperparameters, noise levels and trial counts. `src/vision_pick_place/config.py` loads it into attribute-style objects (`cfg.ik.damping`).
