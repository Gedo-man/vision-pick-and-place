# Vision pick and place

A simulated Franka Panda arm picks up an object it sees through a camera and places it on a target. A neural network estimates what the object is and where it is; inverse kinematics and a fixed script move the arm. Everything runs in the MuJoCo physics simulator.

Project website: https://ak-kalashnikov.github.io/vision-pick-and-place/

| Cube | Cylinder | Sphere |
| --- | --- | --- |
| ![cube](docs/media/demo_cube.gif) | ![cylinder](docs/media/demo_cylinder.gif) | ![sphere](docs/media/demo_sphere.gif) |

These are three successful runs using the camera network, not a random sample.

**Result:** 97 of 100 objects placed within 2.5 cm of the target, using only the camera image to locate the object.

## What was built

1. **Scene.** A Panda arm, three objects (cube, cylinder, sphere), a target marker and a fixed camera. One object is used per episode, at a random position and rotation.
2. **Pose network.** An ImageNet-pretrained ResNet-18 with three outputs: object class, position and yaw. It is trained on 4,800 images rendered in the simulator with random lighting and colours; another 1,200 are kept for validation and testing.
3. **Arm control.** A damped-least-squares inverse kinematics solver, and an 8-step script: move above, descend, close, lift, transfer, lower, open, retreat.
4. **Evaluation.** Scripts that test each part alone and then together, and record why each failed episode failed.

```text
camera image -> pose network -> class, position, yaw -> inverse kinematics + script -> arm
```

More detail: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## Results

| Test | Result |
| --- | --- |
| Pose network, 720 test images | 100% correct class; mean position error 2.5 mm; mean cube yaw error 2.6° |
| Inverse kinematics, 200 targets | all solved; mean position error 1.1 mm after moving the arm |
| Full pipeline, 100 episodes | 97 placed within 2.5 cm (95% CI 91.6–99.0%) |

The numbers come from the JSON files in [`results/`](results). A later re-run of the second and third tests gave the same success counts. The 720-image test was not re-run, because its images were not kept.

## Where it fails

- **Spheres.** All three failures in the full pipeline were spheres: 30 of 33 were placed, against 34 of 34 cubes and 33 of 33 cylinders.
- **Close to the base.** With objects and targets 28–38 cm from the robot's base, only 4 of 15 episodes succeeded, even when the arm was given the true object position. Ten of the failures were targets the inverse kinematics could not solve.
- **Wrong position estimates.** The arm looks once and never corrects itself. To measure this, random error was added to the true object pose (the network is not used in this test), with 50 episodes per level and success within 5 cm:

| Added error (standard deviation) | Success |
| --- | --- |
| none | 100% |
| 5 mm, 2° | 86% |
| 15 mm, 8° | 42% |
| 30 mm, 15° | 16% |

- **A different-looking floor.** MuJoCo 3.12 and newer draw the floor's grid lines in a different place. With MuJoCo 3.17 the network's position error rose from about 2 mm to 28 mm and the full pipeline placed only 18 of 100 objects ([`e2e_mujoco_3_17.json`](results/e2e_mujoco_3_17.json)), so the network depends on the background it was trained on. The install is limited to MuJoCo versions below 3.12.

## Limits

- Simulation only; it has not been run on a real robot.
- One object at a time, one scene and one random seed.
- The arm's movements are scripted, not learned. `residual_env.py` is an unused experiment for learning corrections; no policy has been trained.

## Run it

Needs Python 3.10 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
export MUJOCO_GL=egl          # use osmesa on a machine without a GPU
pytest -q
```

Render a demo using the true object position. This needs no trained network:

```bash
python scripts/render_demo.py --object cube
```

The trained network is not shared, so the camera results cannot be repeated without training it again, and a new network may give different numbers. To train it and run the full pipeline:

```bash
python scripts/generate_dataset.py       # 6,000 images in data/
python scripts/train_vision.py           # writes results/pose_model.pt
python scripts/render_demo.py --object cube --estimator learned
python scripts/run_e2e.py
```

The other results come from `eval_vision.py`, `eval_ik.py`, `run_noise_ablation.py` and `run_failure_characterization.py` in `scripts/`. All settings are in [`configs/default.yaml`](configs/default.yaml).

## Licence

Code: Apache 2.0 (see `LICENSE`). The Panda model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), also Apache 2.0 (see `assets/franka_emika_panda/LICENSE`).
