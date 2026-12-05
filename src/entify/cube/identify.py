import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from entify.cube.paths import MODEL_DIR

INT8_FILE = "model.onnx"
FP32_FILE = "model_fp32.onnx"


class IdentifyError(Exception):
    pass


def latest_model(models_dir=MODEL_DIR):
    folders = [path for path in Path(models_dir).glob("cube_*")
               if path.name[5:].isdigit() and (path / "classes.json").is_file()]
    if not folders:
        raise IdentifyError(f"no cube model in {models_dir}, train one with entify learn")
    return max(folders, key=lambda path: int(path.name[5:]))


def card_input(pixels, height, width):
    """Center-crops an RGB image array to the model's aspect ratio and scales it to the input (1 x 3 x H x W)."""
    image = Image.fromarray(pixels)
    ratio = width / height
    if image.width / image.height > ratio:
        crop_width = round(image.height * ratio)
        left = (image.width - crop_width) // 2
        image = image.crop((left, 0, left + crop_width, image.height))
    else:
        crop_height = round(image.width / ratio)
        top = (image.height - crop_height) // 2
        image = image.crop((0, top, image.width, top + crop_height))
    image = image.resize((width, height), Image.Resampling.BILINEAR)
    return (np.asarray(image, dtype=np.float32) / 255).transpose(2, 0, 1)[None]


class CardIdentifier:
    def __init__(self, model_dir, int8=True):
        self.model_dir = Path(model_dir)
        model_file = self.model_dir / (INT8_FILE if int8 else FP32_FILE)
        for path in (self.model_dir / "classes.json", self.model_dir / "pool.json", model_file):
            if not path.is_file():
                raise IdentifyError(f"{self.model_dir} is not a complete cube model: {path.name} is missing")
        try:
            self.classes = json.loads((self.model_dir / "classes.json").read_text(encoding="utf-8"))
            self.pool = json.loads((self.model_dir / "pool.json").read_text(encoding="utf-8"))
            _, _, self.height, self.width = self.classes["input"]["shape"]
        except (ValueError, KeyError) as error:
            raise IdentifyError(f"{self.model_dir}: unreadable classes.json or pool.json ({error})") from error
        try:
            self.session = ort.InferenceSession(str(model_file), providers=["CPUExecutionProvider"])
        # onnxruntime's load errors (invalid protobuf, invalid graph, ...) share no common base class.
        except Exception as error:
            raise IdentifyError(f"{model_file} cannot be loaded: {error}") from error

    def mask(self, cube_slugs):
        """Classes in the current state of any of the given cubes, as in the app's mask before the softmax."""
        known = {cube["slug"] for cube in self.pool["cubes"]}
        unknown = set(cube_slugs) - known
        if unknown:
            raise IdentifyError(f"unknown cube {', '.join(sorted(unknown))}, known: {', '.join(sorted(known))}")
        mask = np.array([bool(set(card["current"]) & set(cube_slugs)) for card in self.pool["cards"]])
        if not mask.any():
            raise IdentifyError(f"no cards are currently in {', '.join(cube_slugs)}")
        return mask

    def identify(self, pixels, top=5, mask=None):
        logits = self.session.run(None, {"image": card_input(pixels, self.height, self.width)})[0][0]
        if mask is not None:
            logits = np.where(mask, logits, -np.inf)
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        ranked = np.argsort(-probabilities)[:top]
        return [(float(probabilities[index]), self.classes["classes"][index]) for index in ranked
                if probabilities[index] > 0]
