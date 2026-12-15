import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from entify.classification.labels import fit_to_input, load_crop
from entify.classification.mask import crop_box, stored_mask
from entify.storage import MODELS_DIR, folder_number


class IdentifyError(ValueError):
    pass


def get_latest_model(models_dir=MODELS_DIR, prefix="classifier_", classes_file="classes.json"):
    folders = [path for path in Path(models_dir).glob(f"{prefix}*")
               if folder_number(path, prefix) is not None and path.joinpath(classes_file).is_file()]
    if not folders:
        raise IdentifyError(f"no {prefix}<N> model in {models_dir}, train one with entify learn")
    return max(folders, key=lambda path: folder_number(path, prefix))


def model_input(pixels, height, width):
    """An RGB image array as model input (1 x 3 x H x W), center-cropped to the model's aspect ratio."""
    image = fit_to_input(Image.fromarray(pixels), height, width)
    return (np.asarray(image, dtype=np.float32) / 255).transpose(2, 0, 1)[None]


class Identifier:
    """A model from entify learn: its labels, its mask and its ONNX session."""

    def __init__(self, model_dir, int8=True, int8_file="model.onnx", fp32_file="model_fp32.onnx",
                 classes_file="classes.json"):
        self.model_dir = Path(model_dir)
        self.int8 = int8
        model_file = self.model_dir.joinpath(int8_file if int8 else fp32_file)
        classes_path = self.model_dir.joinpath(classes_file)
        for path in (classes_path, model_file):
            if not path.is_file():
                raise IdentifyError(f"{self.model_dir} is not a complete model: {path.name} is missing")
        try:
            classes = json.loads(classes_path.read_text(encoding="utf-8"))
            _, _, self.height, self.width = classes["input"]["shape"]
            self.labels = [entry["label"] for entry in classes["classes"]]
            self.mask = stored_mask(classes.get("mask"))
        except (ValueError, KeyError, TypeError) as error:
            raise IdentifyError(f"{self.model_dir}: unreadable {classes_file}, or a model of an older entify version "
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
