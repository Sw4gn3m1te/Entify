from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
EXIF_ORIENTATION = 0x0112
TRANSPOSED_ORIENTATIONS = (5, 6, 7, 8)


def find_images(path):
    path = Path(path)
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if path.is_file():
        return [path]
    raise FileNotFoundError(f"No such file or directory: {path}")


def open_upright(source):
    """An image file (path or file object) as an RGB PIL image, turned upright by its EXIF orientation."""
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def load_image(path):
    return np.asarray(open_upright(path))


def orientation(image):
    return image.getexif().get(EXIF_ORIENTATION, 1)


def upright_size(path):
    """(width, height) after EXIF rotation, without decoding the pixels."""
    with Image.open(path) as image:
        width, height = image.size
        return (height, width) if orientation(image) in TRANSPOSED_ORIENTATIONS else (width, height)


def save_image(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=figure.dpi, pil_kwargs={"quality": 95, "subsampling": 0})
