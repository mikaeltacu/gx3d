"""Command line: gx3d demo | run | validate | bench."""

import argparse
import shutil
import sys
from pathlib import Path

from . import runner


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gx3d", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="run a ready-made galaxy")
    demo.add_argument("name", nargs="?", default="spirale", choices=runner.demo_names())
    demo.add_argument("--copy", action="store_true", help="only copy its .toml file here, to edit it")
    run = commands.add_parser("run", help="run the galaxy described by a .toml file")
    run.add_argument("config")
    for p in (demo, run):
        p.add_argument("--out", help="output directory")
        p.add_argument("--no-movie", action="store_true")
        p.add_argument("--threads", type=int)
        p.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto",
                       help="graphics card or processor; by default the faster of the two")
    commands.add_parser("validate", help="recover the known modes of a cold and a warm disc")
    bench = commands.add_parser("bench", help="measure the speed on this machine")
    bench.add_argument("--particles", type=float, default=3e6)

    args = parser.parse_args(argv)
    if args.command in ("demo", "run"):
        path = runner.demo_path(args.name) if args.command == "demo" else args.config
        if args.command == "demo" and args.copy:
            target = Path(f"{args.name}.toml")
            if target.exists():
                sys.exit(f"gx3d: {target} is already here; rename or delete it first")
            shutil.copy(path, target)
            print(target)
            return 0
        try:
            runner.run_config(path, args.out, args.threads, movie=not args.no_movie,
                              device=args.device)
        except (OSError, ValueError) as error:
            sys.exit(f"gx3d: {error}")
        return 0
    from . import checks
    if args.command == "validate":
        return 0 if checks.validate() else 1
    checks.bench(int(args.particles))
    return 0
