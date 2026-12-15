import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from entify.classification.labels import fit_to_input, load_crop
from entify.classification.mask import crop_box, stored_mask
from entify.classification.paths import CLASSES_FILE, FP32_FILE, INT8_FILE, MODEL_PREFIX, model_number
from entify.storage import MODELS_DIR


class IdentifyError(ValueError):
    pass


def get_latest_model(models_dir=MODELS_DIR):
    folders = [path for path in Path(models_dir).glob(f"{MODEL_PREFIX}*")
               if model_number(path) is not None and (path / CLASSES_FILE).is_file()]
    if not folders:
        raise IdentifyError(f"no {MODEL_PREFIX}<N> model in {models_dir}, train one with entify learn")
    return max(folders, key=model_number)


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
        for path in (self.model_dir / CLASSES_FILE, model_file):
            if not path.is_file():
                raise IdentifyError(f"{self.model_dir} is not a complete model: {path.name} is missing")
        try:
            classes = json.loads((self.model_dir / CLASSES_FILE).read_text(encoding="utf-8"))
            _, _, self.height, self.width = classes["input"]["shape"]
            self.labels = [entry["label"] for entry in classes["classes"]]
            self.mask = stored_mask(classes.get("mask"))
        except (ValueError, KeyError, TypeError) as error:
            raise IdentifyError(f"{self.model_dir}: unreadable {CLASSES_FILE}, or a model of an older entify version "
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
