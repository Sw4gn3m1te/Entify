from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def storage_dir(name):
    # Keep files in the project's own folders when running from the source tree, otherwise in the user's cache.
    if (PROJECT_ROOT / "pyproject.toml").is_file():
        return PROJECT_ROOT / name
    return Path.home() / ".cache" / "entify" / name
