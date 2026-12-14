import argparse
import contextlib
from pathlib import Path

from entify.images import get_image_paths
from entify.storage import PROJECT_ROOT


def bounded(cast, low=None, high=None):
    """An argparse type: cast(text), which must lie within low and high (None leaves a side open)."""
    if low is not None and high is not None:
        allowed = f"between {low} and {high}"
    else:
        allowed = f"at least {low}" if low is not None else f"at most {high}"

    def parse(text):
        value = cast(text)
        if (low is not None and value < low) or (high is not None and value > high):
            raise argparse.ArgumentTypeError(f"{text} is not {allowed}")
        return value

    parse.__name__ = cast.__name__
    return parse


fraction = bounded(float, 0, 1)
positive = bounded(int, 1)
non_negative_int = bounded(int, 0)
non_negative = bounded(float, 0)
port = bounded(int, 1, 65535)


@contextlib.contextmanager
def exits_on(*errors):
    """Ends the program with the message of any of the errors."""
    try:
        yield
    except errors as error:
        raise SystemExit(f"entify: {error}") from None


@contextlib.contextmanager
def needs_extra(extra, purpose, hint=""):
    """Ends the program with an install hint if a package of the optional dependencies `extra` is missing."""
    try:
        yield
    except ModuleNotFoundError as error:
        raise SystemExit(f'entify: {error}. {purpose} needs extra packages: pip install -e ".[{extra}]"{hint}') from None


def require_image_paths(args):
    paths = get_image_paths(args.path)
    if not paths:
        raise SystemExit(f"entify: no images found in {args.path}")
    return paths


def display_path(path):
    path = Path(path)
    return path.relative_to(PROJECT_ROOT).as_posix() if path.is_relative_to(PROJECT_ROOT) else str(path)


def check_certificate(args):
    if bool(args.cert) != bool(args.key):
        raise SystemExit("entify: --cert and --key go together")


def add_serve_options(parser):
    parser.add_argument(
        "--host", default="127.0.0.1",
        help="address to serve on, the PC's LAN address to reach it from a phone (default: 127.0.0.1)",
    )
    parser.add_argument("--port", type=port, default=1616, help="port to serve on (default: 1616)")
    parser.add_argument(
        "--cert", type=Path, help="TLS certificate (PEM) to serve with instead of a self-signed one, needs --key",
    )
    parser.add_argument("--key", type=Path, help="private key (PEM) of --cert")
