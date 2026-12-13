import json
from pathlib import Path


def box_from_bbox(bbox):
    """COCO's (x, y, width, height) as (x1, y1, x2, y2)."""
    x, y, width, height = bbox
    return [x, y, x + width, y + height]


def bbox_from_box(box, digits=2):
    x1, y1, x2, y2 = box
    return [round(x1, digits), round(y1, digits), round(x2 - x1, digits), round(y2 - y1, digits)]


def category_names(coco):
    return {category["id"]: category["name"] for category in coco["categories"]}


def read_coco(path):
    """COCO annotations and, per image id, its objects as (category name, x1, y1, x2, y2), crowd regions left out."""
    coco = json.loads(Path(path).read_text(encoding="utf-8"))
    names = category_names(coco)
    objects = {image["id"]: [] for image in coco["images"]}
    for annotation in coco["annotations"]:
        if not annotation.get("iscrowd"):
            objects[annotation["image_id"]].append((names[annotation["category_id"]], *box_from_bbox(annotation["bbox"])))
    return coco, objects
