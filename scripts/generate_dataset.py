"""Generate the synthetic pose dataset (renders + settled ground-truth labels).

Usage: MUJOCO_GL=egl python scripts/generate_dataset.py [--n 6000] [--config path]
"""

import argparse
import time

from vision_pick_place.config import load_config
from vision_pick_place.vision.dataset import generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    t0 = time.time()
    root = generate(cfg, n_images=args.n)
    n = args.n or cfg.dataset.n_images
    print(f"generated {n} images in {time.time() - t0:.0f}s -> {root}")


if __name__ == "__main__":
    main()
