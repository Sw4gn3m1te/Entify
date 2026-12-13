import io
import threading
import time

import numpy as np
from PIL import Image, ImageOps

MAX_FRAME_SIDE = 1920


def read_frame(data):
    """A camera frame sent by a page, at most MAX_FRAME_SIDE pixels wide and high; raises OSError if it is no image."""
    with Image.open(io.BytesIO(data)) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((MAX_FRAME_SIDE, MAX_FRAME_SIDE), Image.Resampling.BILINEAR)
    return image


class Recognizer:
    """Models from entify learn on camera frames, one frame at a time so the times stay comparable. Each model crops
    the frame with its own mask."""

    def __init__(self, identifiers):
        self.identifiers = list(identifiers)
        self.lock = threading.Lock()
        for identifier in self.identifiers:
            identifier.identify(np.zeros((64, 64, 3), dtype=np.uint8), 1)

    def recognize(self, image, top):
        """Per model, its top labels with their probabilities and the time it took."""
        results = []
        with self.lock:
            for identifier in self.identifiers:
                start = time.perf_counter()
                ranked = identifier.identify_frame(image, top)
                results.append({
                    "name": identifier.name, "ms": (time.perf_counter() - start) * 1000,
                    "top": [{"label": identifier.labels[class_index], "score": probability}
                            for probability, class_index in ranked],
                })
        return results
