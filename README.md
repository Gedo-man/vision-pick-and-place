# Perception-to-action

A simulated Franka Panda arm that looks at a table through a camera, recognises one of three objects, estimates where it is, and picks it up and places it on a target. Perception is a ResNet-18 pose network; control is damped-least-squares inverse kinematics driving a scripted grasp. Everything runs in MuJoCo.

| Cube | Cylinder | Sphere |
| --- | --- | --- |
| ![cube](docs/media/demo_cube.gif) | ![cylinder](docs/media/demo_cylinder.gif) | ![sphere](docs/media/demo_sphere.gif) |

```text
camera image ──► PoseNet ──► (class, x, y, z, yaw) ──► IK + 8-phase grasp script ──► joint targets ──► MuJoCo
```

## Results

All numbers come from the JSON files in [`results/`](results), one seed, one scene distribution.

| Measure | Result | File |
| --- | --- | --- |
| Pose network, 720 test images | class accuracy 100%; position error mean 2.46 mm, p95 5.17 mm; cube yaw error mean 2.6° | `vision_eval.json` |
| Inverse kinematics, 200 targets | 100% converge; executed error mean 1.08 mm; mean 6.8 iterations | `ik_eval.json` |
| End to end with the pose network, 100 episodes | 97% placed within 2.5 cm (95% CI 91.6–99.0%); 2 drops, 1 place miss | `e2e.json` |

Robustness to pose error, measured by adding Gaussian noise to the true pose (not the network's output), 50 episodes per level, success within 5 cm:

| Noise (position σ, yaw σ) | Success |
| --- | --- |
| none | 100% |
| 5 mm, 2° | 86% |
| 15 mm, 8° | 42% |
| 30 mm, 15° | 16% |

Per-object breakdown and failure modes: `failure_characterization.json`.

## Run it

Python 3.10+. Upgrade pip first: pip 22 (Ubuntu 22.04's default) cannot do the editable install.

```bash
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
MUJOCO_GL=egl pytest -q              # 39 tests, about 10 s
```

Reproduce the results (the dataset is regenerated, not stored):

```bash
export MUJOCO_GL=egl
python scripts/generate_dataset.py         # 6,000 rendered images -> data/pose_dataset
python scripts/train_vision.py             # -> results/pose_model.pt
python scripts/eval_vision.py              # -> results/vision_eval.json
python scripts/eval_ik.py                  # -> results/ik_eval.json
python scripts/run_e2e.py                  # -> results/e2e.json
python scripts/run_noise_ablation.py       # -> results/noise_ablation.json
python scripts/run_failure_characterization.py
python scripts/render_demo.py --object cube
```

All parameters live in [`configs/default.yaml`](configs/default.yaml).

## How it works

[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) explains each library and module: the MuJoCo model, gravity compensation, the IK solver, the grasp state machine, the pose network and the evaluation harness.

## Limits

- Simulation only; no hardware.
- The grasp is scripted. `PickPlaceResidualEnv` (Gymnasium) is ready for a learned correction policy, but none has been trained.
- One seed and one object/lighting distribution.

## Credits

The Panda model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache 2.0; see `assets/franka_emika_panda/LICENSE`).
