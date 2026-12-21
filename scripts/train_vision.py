"""Train the pose network. Usage: python scripts/train_vision.py [--config path]"""

import argparse

import numpy as np
import torch

from vision_pick_place.config import load_config
from vision_pick_place.vision.train import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    train(cfg)


if __name__ == "__main__":
    main()
