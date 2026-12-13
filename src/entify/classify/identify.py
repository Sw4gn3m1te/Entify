import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from entify.classify.labels import fit_to_input, load_crop
from entify.classify.mask import DEFAULT_MASK, crop_box, load_mask, stored_mask
from entify.classify.paths import MODEL_DIR, MODEL_PREFIX

INT8_FILE = "model.onnx"
FP32_FILE = "model_fp32.onnx"


class IdentifyError(Exception):
    pass


def model_number(path):
    number = path.name[len(MODEL_PREFIX):]
    return int(number) if path.name.startswith(MODEL_PREFIX) and number.isdigit() else None


def latest_model(models_dir=MODEL_DIR):
    folders = [path for path in Path(models_dir).glob(f"{MODEL_PREFIX}*")
               if model_number(path) is not None and (path / "classes.json").is_file()]
    if not folders:
        raise IdentifyError(f"no {MODEL_PREFIX}<N> model in {models_dir}, train one with entify learn")
    return max(folders, key=model_number)


def training_data(model_dir):
    """The training data folder a model from entify learn names in its metrics.json, or None."""
    try:
        metrics = json.loads((Path(model_dir) / "metrics.json").read_text(encoding="utf-8"))
        return Path(metrics["data"]["training_data"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def model_input(pixels, height, width):
    """An RGB image array as model input (1 x 3 x H x W), center-cropped to the model's aspect ratio."""
    image = fit_to_input(Image.fromarray(pixels), height, width)
    return (np.asarray(image, dtype=np.float32) / 255).transpose(2, 0, 1)[None]


class Identifier:
    """A model from entify learn: its labels, its mask and its ONNX session."""

    def __init__(self, model_dir, int8=True):
        self.model_dir = Path(model_dir)
        self.int8 = int8
        model_file = self.model_dir / (INT8_FILE if int8 else FP32_FILE)
        for path in (self.model_dir / "classes.json", model_file):
            if not path.is_file():
                raise IdentifyError(f"{self.model_dir} is not a complete model: {path.name} is missing")
        try:
            classes = json.loads((self.model_dir / "classes.json").read_text(encoding="utf-8"))
            _, _, self.height, self.width = classes["input"]["shape"]
            self.labels = [entry["label"] for entry in classes["classes"]]
            # Models of entify 0.6 have no mask; they were all trained on the card crop.
            self.mask = stored_mask(classes["mask"]) if "mask" in classes else load_mask(DEFAULT_MASK)
        except (ValueError, KeyError, TypeError) as error:
            raise IdentifyError(f"{self.model_dir}: unreadable classes.json, or a model of an older entify version "
                                f"without labels ({error})") from error
        try:
            self.session = ort.InferenceSession(str(model_file), providers=["CPUExecutionProvider"])
        # onnxruntime's load errors (invalid protobuf, invalid graph, ...) share no common base class.
        except Exception as error:
            raise IdentifyError(f"{model_file} cannot be loaded: {error}") from error

    @property
    def name(self):
        return f"{self.model_dir.name} ({'int8' if self.int8 else 'fp32'})"

    def identify(self, pixels, top=5):
        """The top classes of an image that already is the crop, as (probability, class_index), most likely first."""
        logits = self.session.run(None, {"image": model_input(pixels, self.height, self.width)})[0][0]
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        ranked = np.argsort(-probabilities)[:top]
        return [(float(probabilities[index]), int(index)) for index in ranked]

    def identify_frame(self, image, top=5):
        """The top classes of a PIL camera frame, cropped with the model's mask."""
        return self.identify(np.asarray(image.crop(crop_box(self.mask, image.width, image.height))), top)

    def identify_file(self, path, top=5):
        """The top classes of an image file: as it is if tagged cropped, else cropped with the model's mask."""
        return self.identify(np.asarray(load_crop(path, self.mask)), top)
