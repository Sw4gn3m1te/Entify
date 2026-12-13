import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageOps

from entify.classify.mask import crop_box
from entify.images import find_images

CROPPED_TAG = "cropped"


def folder_name(label, split=""):
    """The folder of a label's images; with split (a mask's), only the part before it counts."""
    name = (label.split(split)[0] if split else label).strip()
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", name).strip(" .")
    if not name:
        raise ValueError(f"the label {label!r} gives an empty folder name")
    return name


def read_labels(labels_file, split=""):
    """The labels of a CSV (first column) in file order; two labels may not share a folder."""
    with open(labels_file, newline="", encoding="utf-8-sig") as file:
        labels = [row[0].strip() for row in csv.reader(file) if row and row[0].strip()]
    if not labels:
        raise ValueError("no labels in the first column")
    folders = {}
    for label in labels:
        key = folder_name(label, split).casefold()
        if key in folders:
            raise ValueError(f"{folders[key]!r} and {label!r} share the folder {folder_name(label, split)!r}")
        folders[key] = label
    return labels


def is_cropped(path):
    """Images tagged cropped (name_cropped.jpg, name_table-cropped.jpg) already are the model's crop."""
    stem = Path(path).stem
    return "_" in stem and CROPPED_TAG in stem.rsplit("_", 1)[1].split("-")


def fit_to_input(image, height, width):
    """Center-crops a PIL image to the aspect ratio of the model input and scales it to the input size."""
    ratio = width / height
    if image.width / image.height > ratio:
        crop_width = round(image.height * ratio)
        left = (image.width - crop_width) // 2
        image = image.crop((left, 0, left + crop_width, image.height))
    else:
        crop_height = round(image.width / ratio)
        top = (image.height - crop_height) // 2
        image = image.crop((0, top, image.width, top + crop_height))
    return image.resize((width, height), Image.Resampling.BILINEAR)


def load_upright(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def load_crop(path, mask):
    """An image as the model gets it: as it is if tagged cropped, else the mask's crop of the camera frame."""
    image = load_upright(path)
    return image if is_cropped(path) else image.crop(crop_box(mask, image.width, image.height))


@dataclass
class LabelledImages:
    labels: list
    paths: list = field(default_factory=list)
    classes: list = field(default_factory=list)
    empty: list = field(default_factory=list)
    unlisted: list = field(default_factory=list)


def labelled_images(labels, folder, split=""):
    """The images in one subfolder per label (names compared case-insensitively); labels without images and
    folders without a label are listed."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a folder")
    subfolders = {path.name.casefold(): path for path in folder.iterdir() if path.is_dir()}
    found = LabelledImages(labels)
    for class_index, label in enumerate(labels):
        label_folder = subfolders.pop(folder_name(label, split).casefold(), None)
        paths = find_images(label_folder) if label_folder else []
        if not paths:
            found.empty.append(label)
        found.paths += paths
        found.classes += [class_index] * len(paths)
    found.unlisted = sorted(path.name for path in subfolders.values())
    return found
