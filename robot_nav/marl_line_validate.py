"""Draw paths for any number of robots and watch a trained policy follow them.

Run: python -m robot_nav.marl_line_validate [--random 5] [--model IGA-line]
"""
import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

from robot_nav.validate.runner import (DEFAULT_CHECKPOINTS, DEFAULT_WORLD, World,
                                       checkpoint_name, load_actor, resolve_checkpoint)


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="checkpoint name (e.g. IGA-line) or actor .pth path "
                        "(default: newest actor checkpoint in --checkpoint-dir)")
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINTS)
    parser.add_argument("--world", type=Path, default=DEFAULT_WORLD,
                        help="world file the model was trained in")
    parser.add_argument("--random", type=int, metavar="N",
                        help="start with N random curves (press r for a new set)")
    parser.add_argument("--seed", type=int, help="seed for reproducible random curves")
    parser.add_argument("--device", default="cpu")
    config = parser.parse_args(args)
    if config.random is not None and config.random < 1:
        parser.error("--random needs at least one robot")

    if matplotlib.get_backend().lower() == "agg":
        parser.error("matplotlib has no window backend; install one with 'pip install PyQt6'")
    world = World.load(config.world)
    try:
        path = resolve_checkpoint(config.model, config.checkpoint_dir)
        actor = load_actor(path, world.state_dim, config.device)
        label = checkpoint_name(path)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    from robot_nav.validate.canvas import Validator
    plt.rcParams["toolbar"] = "None"
    validator = Validator(actor, world, label, config.device,
                          random_count=config.random, seed=config.seed)
    plt.show()
    validator.stop_run()


if __name__ == "__main__":
    main()
