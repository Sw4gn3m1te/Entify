import argparse

from entify import __version__
from entify.cli import classification, detection


def build_parser():
    parser = argparse.ArgumentParser(prog="entify", description="Count and mark objects in images.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    detection.add_parsers(commands)
    classification.add_parsers(commands)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.handler(args)
    except FileNotFoundError as error:
        raise SystemExit(f"entify: {error}")
