from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def get_storage_dir(name):
    # Keep files in the project's own folders when running from the source tree, otherwise in the user's cache.
    if (PROJECT_ROOT / "pyproject.toml").is_file():
        return PROJECT_ROOT / name
    return Path.home() / ".cache" / "entify" / name


DATA_DIR = get_storage_dir("data")
MODELS_DIR = get_storage_dir("models")


def folder_number(path, prefix):
    """N of a folder named <prefix>N, else None."""
    name = Path(path).name
    number = name[len(prefix):]
    return int(number) if name.startswith(prefix) and number.isdigit() else None


def get_next_numbered_dir(parent, prefix):
    """parent/<prefix>N with N one above the highest number in use."""
    numbers = [folder_number(path, prefix) for path in Path(parent).glob(f"{prefix}*")]
    return Path(parent) / f"{prefix}{max((n for n in numbers if n is not None), default=0) + 1}"
