"""Entry point for the football simulation project.

Usage
-----
    python run.py play                # graphical match (Pygame 2D window)
    python run.py headless            # one match, no window, fast
    python run.py trials 200          # aggregate statistics over N matches
    python run.py train               # train the RL agent (2000 matches)
    python run.py train --episodes 5000
    python run.py train-ui            # graphical training dashboard with live stats
    python run.py watch               # watch a trained RL agent play (2D)
    python run.py watch rl/model.npz  # watch a specific model file (2D)
    python run.py console             # text-only 90-minute match
    python run.py play3d              # 3D match with PyBullet + OpenGL
    python run.py play3d --rl         # 3D match with RL-controlled home team
    python run.py headless3d          # 3D physics only, no window

All commands run from the project root. The `src/` package is added to
the Python path automatically.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))


def cmd_console():
    from core.match_sim import create_match
    create_match().play()


def cmd_play():
    from ui.main import main
    main()


def cmd_headless():
    from ui.main import run_headless
    run_headless()


def cmd_trials(n):
    from ui.main import run_trials
    run_trials(n)


def cmd_train(**kwargs):
    from rl.train import main as train_main

    # Strip argv and replace with our own so argparse sees the right args
    old_argv = sys.argv
    sys.argv = ["rl/train.py"]
    for k, v in kwargs.items():
        if v is not None:
            flag = "--" + k.replace("_", "-")
            sys.argv.extend([flag, str(v)])
    try:
        train_main()
    finally:
        sys.argv = old_argv


def cmd_play3d(**kwargs):
    from ui.main3d import main as main3d

    old_argv = sys.argv
    sys.argv = ["main3d.py"]
    for k, v in kwargs.items():
        if v is True:
            sys.argv.append(f"--{k}")
        elif v is not None:
            sys.argv.extend([f"--{k}", str(v)])
    try:
        main3d()
    finally:
        sys.argv = old_argv


def cmd_headless3d(**kwargs):
    from ui.main3d import main as main3d

    old_argv = sys.argv
    sys.argv = ["main3d.py", "--headless"]
    for k, v in kwargs.items():
        if v is True:
            sys.argv.append(f"--{k}")
        elif v is not None:
            sys.argv.extend([f"--{k}", str(v)])
    try:
        main3d()
    finally:
        sys.argv = old_argv


def cmd_watch(model="models/model.npz", seed=None, quiet=False):
    old_argv = sys.argv
    sys.argv = ["rl/play.py", model]
    if seed is not None:
        sys.argv.extend(["--seed", str(seed)])
    if quiet:
        sys.argv.append("--quiet")
    try:
        from rl.play import main as play_main
        play_main()
    finally:
        sys.argv = old_argv


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    command = sys.argv[1]
    args = sys.argv[2:]

    if command == "console":
        cmd_console()
    elif command == "play":
        cmd_play()
    elif command == "headless":
        cmd_headless()
    elif command == "play3d":
        kwargs = {}
        if "--rl" in args:
            kwargs["rl"] = True
        cmd_play3d(**kwargs)
    elif command == "headless3d":
        kwargs = {}
        if "--rl" in args:
            kwargs["rl"] = True
        cmd_headless3d(**kwargs)
    elif command == "trials":
        n = int(args[0]) if args else 200
        cmd_trials(n)
    elif command == "train":
        kwargs = {}
        for i, a in enumerate(args):
            if a == "--episodes" and i + 1 < len(args):
                kwargs["episodes"] = int(args[i + 1])
            elif a == "--eval-every" and i + 1 < len(args):
                kwargs["eval_every"] = int(args[i + 1])
            elif a == "--eval-episodes" and i + 1 < len(args):
                kwargs["eval_episodes"] = int(args[i + 1])
            elif a == "--lr" and i + 1 < len(args):
                kwargs["lr"] = float(args[i + 1])
            elif a == "--gamma" and i + 1 < len(args):
                kwargs["gamma"] = float(args[i + 1])
            elif a == "--entropy" and i + 1 < len(args):
                kwargs["entropy"] = float(args[i + 1])
            elif a == "--seed" and i + 1 < len(args):
                kwargs["seed"] = int(args[i + 1])
            elif a == "--out" and i + 1 < len(args):
                kwargs["out"] = args[i + 1]
        cmd_train(**kwargs)
    elif command == "train-ui":
        from ui.train_ui import main as train_ui_main
        train_ui_main()
    elif command == "watch":
        model = args[0] if args else "models/model.npz"
        seed = None
        quiet = False
        for a in args[1:]:
            if a == "--quiet":
                quiet = True
        cmd_watch(model=model, seed=seed, quiet=quiet)
    else:
        print(f"Unknown command: {command}")
        print(__doc__)


if __name__ == "__main__":
    main()
