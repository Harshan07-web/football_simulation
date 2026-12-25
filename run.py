"""Entry point for the football simulation project.

Usage
-----
    python run.py play                # graphical match (Pygame 2D window)
    python run.py headless            # one match, no window, fast
    python run.py trials 200          # aggregate statistics over N matches
    python run.py train               # train the RL agent (2000 matches)
    python run.py train --episodes 5000
    python run.py train3d             # train/fine-tune RL directly in 3D physics
    python run.py train-mappo         # train continuous multi-agent PPO via self-play
    python run.py eval                # benchmark Heuristic vs RL vs MAPPO in 3D
    python run.py train-ui            # graphical training dashboard with live stats
    python run.py watch               # watch a trained RL agent play (2D)
    python run.py watch rl/model.npz  # watch a specific model file (2D)
    python run.py console             # text-only 90-minute match
    python run.py play3d              # 3D match with PyBullet + OpenGL
    python run.py play3d --rl         # 3D match with RL-controlled home team
    python run.py headless3d          # 3D physics only, no window
    python run.py web                 # watch 3D match in your web browser
    python run.py web --rl            # browser viewer with RL-controlled home team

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


def _run_with_argv(fn, argv):
    old_argv = sys.argv
    sys.argv = argv
    try:
        fn()
    finally:
        sys.argv = old_argv


def cmd_train(*raw_args, **kwargs):
    from rl.train import main as train_main

    argv = ["rl/train.py", *raw_args]
    for k, v in kwargs.items():
        if v is not None:
            flag = "--" + k.replace("_", "-")
            argv.extend([flag, str(v)])
    _run_with_argv(train_main, argv)


def cmd_train3d(*raw_args, **kwargs):
    from rl.train3d import main as train3d_main

    argv = ["rl/train3d.py", *raw_args]
    for k, v in kwargs.items():
        if v is not None:
            flag = "--" + k.replace("_", "-")
            argv.extend([flag, str(v)])
    _run_with_argv(train3d_main, argv)


def cmd_train_mappo(*raw_args, **kwargs):
    from rl.train_mappo import main as mappo_main

    argv = ["rl/train_mappo.py", *raw_args]
    for k, v in kwargs.items():
        if v is not None:
            flag = "--" + k.replace("_", "-")
            argv.extend([flag, str(v)])
    _run_with_argv(mappo_main, argv)


def cmd_eval(*raw_args, **kwargs):
    from rl.eval_bench import main as eval_main

    argv = ["rl/eval_bench.py", *raw_args]
    for k, v in kwargs.items():
        if v is not None:
            flag = "--" + k.replace("_", "-")
            argv.extend([flag, str(v)])
    _run_with_argv(eval_main, argv)


def cmd_web(*raw_args, **kwargs):
    from web.server import main as web_main

    argv = ["web/server.py", *raw_args]
    for k, v in kwargs.items():
        flag = "--" + k.replace("_", "-")
        if v is True:
            argv.append(flag)
        elif v is not None and v is not False:
            argv.extend([flag, str(v)])
    _run_with_argv(web_main, argv)


def cmd_play3d(*raw_args, **kwargs):
    from ui.main3d import main as main3d

    argv = ["main3d.py", *raw_args]
    for k, v in kwargs.items():
        flag = "--" + k.replace("_", "-")
        if v is True:
            argv.append(flag)
        elif v is not None and v is not False:
            argv.extend([flag, str(v)])
    _run_with_argv(main3d, argv)


def cmd_headless3d(*raw_args, **kwargs):
    from ui.main3d import main as main3d

    argv = ["main3d.py", "--headless", *raw_args]
    for k, v in kwargs.items():
        flag = "--" + k.replace("_", "-")
        if v is True:
            argv.append(flag)
        elif v is not None and v is not False:
            argv.extend([flag, str(v)])
    _run_with_argv(main3d, argv)


def cmd_watch(model="models/model.npz", seed=None, quiet=False, raw_args=None):
    from rl.play import main as play_main

    if raw_args is not None:
        argv = ["rl/play.py", *raw_args]
    else:
        argv = ["rl/play.py", model]
        if seed is not None:
            argv.extend(["--seed", str(seed)])
        if quiet:
            argv.append("--quiet")
    _run_with_argv(play_main, argv)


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
        cmd_play3d(*args)
    elif command == "headless3d":
        cmd_headless3d(*args)
    elif command == "trials":
        if args:
            try:
                n = int(args[0])
            except ValueError:
                print(f"Invalid trial count: {args[0]}")
                return
        else:
            n = 200
        cmd_trials(n)
    elif command == "train":
        cmd_train(*args)
    elif command == "train3d":
        cmd_train3d(*args)
    elif command == "train-mappo":
        cmd_train_mappo(*args)
    elif command == "eval":
        cmd_eval(*args)
    elif command == "train-ui":
        from ui.train_ui import main as train_ui_main
        train_ui_main()
    elif command == "web":
        cmd_web(*args)
    elif command == "watch":
        cmd_watch(raw_args=args)
    else:
        print(f"Unknown command: {command}")
        print(__doc__)


if __name__ == "__main__":
    main()
