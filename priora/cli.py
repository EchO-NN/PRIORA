"""Select a PRIORA adapter without loading the other environments."""

import argparse
import sys
from importlib import import_module

ADAPTERS = {
    "generic": (
        "priora.generic.__main__",
        "Offline example and adapter API for new platforms",
    ),
    "robodojo": (
        "priora.robodojo.cli",
        "RoboDojo dual-arm tasks, optional WALL proposals",
    ),
    "robocoliseum": (
        "priora.robocoliseum.__main__",
        "RoboColiseum II local evaluation",
    ),
    "behavior": ("priora.behavior.__main__", "BEHAVIOR-1K 2026 with R1Pro"),
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in {"cases", "check", "run"}:
        args.insert(0, "robodojo")  # Original RoboDojo commands.
    parser = argparse.ArgumentParser(
        prog="priora",
        description="Choose a platform. Run priora <platform> --help for its options.",
    )
    sub = parser.add_subparsers(title="platforms", required=True)
    for name, (_, description) in ADAPTERS.items():
        sub.add_parser(name, help=description).set_defaults(platform=name)
    if not args:
        parser.print_help()
        return
    platform = parser.parse_args(args[:1]).platform
    module, _ = ADAPTERS[platform]
    return import_module(module).main(args[1:])
