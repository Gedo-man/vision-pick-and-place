# Robot arm project, explained and rebuild plan

Perception-to-action is a simulated robot arm that looks at a table, figures out what object is there and where, and picks it up and drops it on a green target. It already works 97 times out of 100. The rebuild turns it from a one-trick script into a project that shows perception, planning, control and honest evaluation.

## The project in one picture

```text
  CAMERA            BRAIN 1: SEE             BRAIN 2: MOVE                 BODY
  ------            ------------             -------------                 ----
  photo of   --->   neural network    --->   inverse kinematics    --->   simulated
  the table         "it's a cube,            "to reach there, set          Franka arm
                     at x=0.48, y=0.10,       joint 1 to 0.3 rad,          in MuJoCo
                     turned 20 degrees"       joint 2 to -0.8 ..."         physics
```

That is the whole idea of “perception to action”: turn pixels into a position, then turn a position into motor commands.

## The five pieces, in plain words

### 1. The world: MuJoCo

MuJoCo is a physics engine, like a video-game engine built for robotics research. You describe the robot and the scene in an XML file: the arm’s links and joints, its motors, a table, a cube, a cylinder, a sphere, lights and two cameras. MuJoCo then calculates gravity, friction and collisions 500 times per simulated second, and can take a photo from any camera.

The arm is a **Franka Panda**, a real 7-joint research robot. Its model comes from Google DeepMind’s MuJoCo Menagerie, so it moves like the real one.

One realistic touch: real Pandas cancel out gravity internally. The simulated motors don’t, so the code adds that correction on every step. Without it the arm sags about 6 mm and misses.

### 2. Seeing: the pose network

The robot gets one photo from a fixed camera. A neural network (ResNet-18, a standard image model) reads that photo and outputs three answers:

- **Which object** (cube, cylinder or sphere)
- **Where it is** (x, y, z in metres)
- **How it is turned** (yaw angle; only matters for the cube, since a cylinder or sphere looks the same from every angle)

It learned this from 6,000 simulated photos where the true answer was known, with random lighting and colours so it doesn’t memorise one look. On 720 photos it never saw, it named every object correctly and was off by 2.5 mm on average.

### 3. Reaching: inverse kinematics (IK)

Knowing *where* the object is isn’t enough; the robot needs joint angles. Inverse kinematics answers: “what angles for my 7 joints put my gripper exactly there, pointing down?”

There is no simple formula for a 7-joint arm, so the code guesses and corrects:

1. Check where the gripper is now and how far from the goal.
2. Ask MuJoCo how each joint would move the gripper (the Jacobian).
3. Nudge all joints a little in the direction that shrinks the error, with a safety damper so they never jump wildly.
4. Repeat until the gripper is within 1 mm. This usually takes about 7 rounds.

Because the arm has 7 joints but the task only needs 6, there is one spare direction of movement. The code uses it to keep the elbow near a comfortable home pose.

### 4. Acting: the pick-and-place script

The arm follows a fixed recipe of 8 steps:

1. Hover above the object
2. Lower down to it
3. Close the gripper
4. Lift, then check the object came up with it
5. Carry it over the target
6. Lower it
7. Open the gripper
8. Move away

If something goes wrong it records why: couldn’t reach (IK failure), missed the grab, dropped it, or put it down in the wrong spot.

### 5. Grading: the evaluation

Scripts run hundreds of episodes with random object positions and save the results as JSON files. Success means the object ended up within 5 cm (or a strict 2.5 cm) of the target. Every rate comes with a 95% confidence interval.

## What it achieves today

| Test | Result |
| --- | --- |
| Recognising the object | 100% of 720 test photos |
| Locating the object | 2.5 mm average error |
| Reaching a target with IK | 200 of 200 reached, about 1 mm accuracy |
| Full pick and place, using the network | 97 of 100 episodes succeed |

**The weak spot.** A separate test pretended the eyes were worse by adding random error to the true position: at 1.5 cm of error success drops to 42%, at 3 cm to 16%. The arm commits to its first guess and never looks again, so a bad guess means a missed grab.

## What option B meant

That weak-spot test used the simulator’s *true* position plus fake noise, not the network. Option B reruns it with the real network looking through a degraded camera (blur, darker light, camera nudged), several times with different random seeds. That shows how the *actual* system breaks, which is a more honest headline.

## Rebuild plan

Goal: a project a robotics reviewer can understand in 30 seconds from the README, then dig into. Each stage ends with something you can show.

| Stage | What gets built | What it shows a reviewer | Size |
| --- | --- | --- | --- |
| 1. Understand | You run the demo and the tests yourself; we walk through each module together | You can explain every line | 1 to 2 sessions |
| 2. Honest robustness | Option B: real network under camera degradation, 5 seeds, confidence intervals | Evaluation discipline | 1 to 2 days |
| 3. Closed loop | After the lift check fails, look again and retry; re-estimate the pose just before grasping | Feedback control, the step from scripted to reactive | 2 to 3 days |
| 4. Clutter | Two or three objects at once; the network finds the requested one | Perception beyond one object | 3 to 4 days |
| 5. Learned correction (optional) | Train a small reinforcement-learning policy that nudges the grasp point; compare against stage 3 | Learning-based control, with an honest baseline | about 1 week |
| 6. Showcase | README with GIFs before and after retry, a results chart, an architecture diagram, a 1-minute video | Communication | 1 day |

Stage 3 is the one that most changes the story: the 42% medium-noise result should climb a lot once the arm can notice a failed grab and try again. That before-and-after comparison is the headline.

## Decision needed

Which stages to include. Recommended: 1, 2, 3 and 6 first, then decide on 4 and 5 once stage 3’s numbers are in.
