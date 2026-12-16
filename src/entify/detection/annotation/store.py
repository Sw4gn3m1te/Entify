import json
from datetime import date
from pathlib import Path

from entify.formats.coco import CocoCategories, bbox_from_box, box_from_bbox, category_names

ANNOTATIONS_FILE = "annotations.json"


class CheckedImages:
    """Checked images and their objects as a COCO file, file_name absolute so compare and tune find the images.

    Extra fields: images "entify_complete" (all objects checked), "entify_checked" (fully checked categories, from
    check -s); annotations "entify_source" (model, adjusted, manual or snapped).
    """

    def __init__(self, folder, categories, model_name):
        self.path = Path(folder).joinpath(ANNOTATIONS_FILE)
        self.model_name = model_name
        self.categories = CocoCategories.from_names(categories)
        self.images = {}
        if self.path.exists():
            self.load(categories)

    def load(self, categories):
        coco = json.loads(self.path.read_text(encoding="utf-8"))
        self.categories = CocoCategories.from_coco(coco)
        self.categories.add(categories)
        names = category_names(coco)
        objects = {image["id"]: [] for image in coco["images"]}
        for annotation in coco["annotations"]:
            objects[annotation["image_id"]].append({
                "box": box_from_bbox(annotation["bbox"]),
                "category": names[annotation["category_id"]],
                "source": annotation.get("entify_source", "manual"),
                "score": annotation.get("score"),
            })
        self.images = {
            image["file_name"]: {
                "width": image["width"], "height": image["height"],
                "complete": image.get("entify_complete", False), "checked": image.get("entify_checked", []),
                "objects": objects[image["id"]],
            }
            for image in coco["images"]
        }

    def get(self, image_path):
        return self.images.get(str(Path(image_path).resolve()))

    def put(self, image_path, size, objects, complete, checked=()):
        width, height = size
        self.images[str(Path(image_path).resolve())] = {
            "width": width, "height": height, "complete": complete, "checked": sorted(set(checked)), "objects": objects,
        }
        self.save()

    def save(self):
        images, annotations = [], []
        for image_id, (file_name, image) in enumerate(sorted(self.images.items()), 1):
            images.append({
                "id": image_id, "file_name": file_name, "width": image["width"], "height": image["height"],
                "entify_complete": image["complete"],
            })
            if image["checked"]:
                images[-1]["entify_checked"] = image["checked"]
            for item in image["objects"]:
                x1, y1, x2, y2 = item["box"]
                annotation = {
                    "id": len(annotations) + 1, "image_id": image_id,
                    "category_id": self.categories.id(item["category"]), "bbox": bbox_from_box(item["box"]),
                    "area": round((x2 - x1) * (y2 - y1), 2), "iscrowd": 0, "entify_source": item["source"],
                }
                if item.get("score") is not None:
                    annotation["score"] = round(item["score"], 4)
                annotations.append(annotation)
        coco = {
            "info": {"description": f"Entify check with model {self.model_name}", "date_created": date.today().isoformat()},
            "images": images,
            "annotations": annotations,
            "categories": self.categories.to_coco(),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_suffix(".part")
        partial.write_text(json.dumps(coco, indent=1), encoding="utf-8")
        partial.replace(self.path)
