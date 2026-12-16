from pathlib import Path

import numpy as np
from PIL import ExifTags, Image, ImageOps

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
# 1 normal, 2 mirrored, 3 rotated 180°, 4 flipped, 5 mirrored+90°, 6 90°, 7 mirrored+270°, 8 270°
TRANSPOSED_ORIENTATIONS = (5, 6, 7, 8)


def is_image_file(path):
    return path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()


# if path is an image file returns [path] 
def get_image_paths(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No such file or directory: {path}")
    if path.is_dir():
        return sorted(p for p in path.iterdir() if is_image_file(p))
    return [path] if is_image_file(path) else []


def open_upright(source):
    """An image file (path or file object) as an RGB PIL image, turned upright by its EXIF orientation."""
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def load_image(path):
    return np.asarray(open_upright(path))


def get_exif_orientation(image):
    return image.getexif().get(ExifTags.Base.Orientation, 1)


def get_upright_size(path):
    """(width, height) after EXIF rotation, without decoding the pixels."""
    with Image.open(path) as image:
        if get_exif_orientation(image) in TRANSPOSED_ORIENTATIONS:
            return image.height, image.width
        return image.size


def resize(image, size, resample=Image.BILINEAR):
    """The image array stretched to size (height, width), without keeping its aspect ratio or cropping."""
    height, width = size
    return np.asarray(Image.fromarray(image).resize((width, height), resample))
