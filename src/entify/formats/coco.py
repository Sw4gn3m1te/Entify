import json
from pathlib import Path

COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)

OFFICIAL_IDS = dict(zip(COCO_CLASSES, (
    *range(1, 12), *range(13, 26), 27, 28, *range(31, 45), *range(46, 66), 67, 70, *range(72, 83), *range(84, 91),
)))


class CocoCategories:
    """COCO category ids by name. An id once given never changes, a new name gets the highest id + 1."""

    def __init__(self, ids):
        self.ids = dict(ids)

    @classmethod
    def from_coco(cls, coco):
        return cls({category["name"]: category["id"] for category in coco["categories"]})

    @classmethod
    def from_names(cls, names):
        """The official COCO ids for the COCO categories, otherwise 1, 2, ... in the given order."""
        names = tuple(names)
        return cls(OFFICIAL_IDS if names == COCO_CLASSES else {name: index for index, name in enumerate(names, 1)})

    def add(self, names):
        for name in names:
            self.id(name)

    def id(self, name):
        if name not in self.ids:
            self.ids[name] = max(self.ids.values(), default=0) + 1
        return self.ids[name]

    def to_coco(self):
        return [{"id": index, "name": name} for name, index in sorted(self.ids.items(), key=lambda item: item[1])]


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
