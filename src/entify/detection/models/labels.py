import json
import re
from pathlib import Path

from entify.formats.coco import COCO_CLASSES
from entify.formats.pascal_voc import PASCAL_VOC_CLASSES

BACKGROUND = "background"

# Category names of KerasHub presets, matched by preset name. Presets not listed here need a label file.
BUILTIN_LABELS = (
    (r"dfine_.*_(coco|obj2coco.*?)(_v\d+)?", COCO_CLASSES),
    (r"deeplab_v3_.*_pascalvoc(_v\d+)?", PASCAL_VOC_CLASSES),
)


def get_builtin_labels(preset):
    for pattern, labels in BUILTIN_LABELS:
        if re.fullmatch(pattern, Path(str(preset)).name):
            return labels
    return None


def read_labels(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        labels = json.loads(text)
        if isinstance(labels, dict):
            labels = labels.get("labels")
    else:
        labels = [line.strip() for line in text.splitlines() if line.strip()]
    if not isinstance(labels, list) or not labels or not all(isinstance(label, str) for label in labels):
        raise ValueError(f"{path} must contain a list of category names")
    return tuple(labels)
