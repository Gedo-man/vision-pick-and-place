"""Perception-to-action: vision-guided pick-and-place in MuJoCo.

Pipeline: pose estimation (ResNet18 regression head) -> damped-least-squares
inverse kinematics -> scripted pick-and-place on a Franka Panda.
"""

__version__ = "0.1.0"
