import json
import re
import threading
from datetime import datetime
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from entify.classification.frames import frame_from
from entify.classification.inference.recognize import Recognizer
from entify.classification.labels import folder_name, read_label_csv
from entify.classification.mask import DEFAULT_MASK, Mask, page_mask
from entify.images import get_image_paths
from entify.storage import DATA_DIR
from entify.web import page_app, read_body, serve_phone_page

DEFAULT_OUT = DATA_DIR.joinpath("classify", "photos")
MAX_PHOTO_BYTES = 40 * 1024 * 1024
DETECT_FRAMES = 3
SIGNATURES = {b"\xff\xd8\xff": ".jpg", b"\x89PNG": ".png", b"RIFF": ".webp"}
TAG = re.compile(r"[^\W_]+")


def photo_suffix(data):
    for signature, suffix in SIGNATURES.items():
        if data.startswith(signature):
            return suffix
    raise ValueError("not a JPEG, PNG or WebP image")


def tag_part(tags, known):
    chosen = [tag for tag in tags if tag in known]
    return "_" + "-".join(chosen) if chosen else ""


def load_tags(tags_file):
    groups = json.loads(Path(tags_file).read_text(encoding="utf-8"))
    if not isinstance(groups, dict) or not all(isinstance(values, list) for values in groups.values()):
        raise ValueError("expected an object of tag groups, each a list of tags")
    seen = set()
    for group, values in groups.items():
        for tag in values:
            # Tags become part of the file name, joined by "-" after a "_".
            if not isinstance(tag, str) or not TAG.fullmatch(tag):
                raise ValueError(f"tag {tag!r} in {group} may only contain letters and digits")
            if tag in seen:
                raise ValueError(f"tag {tag!r} appears more than once")
            seen.add(tag)
    return groups


def load_labels(labels_file, split):
    return sorted(read_label_csv(labels_file, split), key=str.casefold)


class Detector:
    """The model's first guess on a frame and whether it is sure; only labels of the labels file count, never the
    label of photos without an object."""

    def __init__(self, recognizer, labels, nothing, confidence):
        self.recognizer = recognizer
        self.labels = {label.casefold(): label for label in labels if label.casefold() != nothing.casefold()}
        self.confidence = confidence

    def detect(self, image):
        best = self.recognizer.recognize(image, 1)[0]["top"][0]
        label = self.labels.get(best["label"].casefold())
        return {"label": label or best["label"], "score": best["score"],
                "sure": bool(label and best["score"] >= self.confidence)}

    @classmethod
    def load(cls, labels, mask, model_dir, confidence):
        """A Detector for the model; raises ValueError without labels, IdentifyError for an unusable model."""
        if not labels:
            raise ValueError("detecting needs the labels to detect, give them with --labels")
        from entify.classification.inference.identify import Identifier

        identifier = Identifier(model_dir)
        listed = {label.casefold() for label in labels}
        unlisted = sum(label.casefold() not in listed for label in identifier.labels)
        print(f"Detecting with model {model_dir} (probability {confidence:.0%}+)"
              + (f", {unlisted} of its labels are not in the labels file and never detected" if unlisted else ""))
        if identifier.mask.name != mask.name:
            print(f"Note: the model was trained with mask {identifier.mask.name}, the page shows mask {mask.name}; "
                  "the model crops the frame with its own mask")
        return cls(Recognizer([identifier]), labels, mask.nothing, confidence)


class PhotoStore:
    def __init__(self, out, tags, split):
        self.out = Path(out)
        self.split = split
        self.known_tags = {tag for values in tags.values() for tag in values}
        self.lock = threading.Lock()

    def counts(self):
        if not self.out.is_dir():
            return {}
        return {folder.name: len(get_image_paths(folder)) for folder in self.out.iterdir() if folder.is_dir()}

    def save(self, label, tags, data):
        folder = self.out.joinpath(folder_name(label, self.split))
        suffix = photo_suffix(data)
        with self.lock:
            folder.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
            path = folder.joinpath(f"{stamp}{tag_part(tags, self.known_tags)}{suffix}")
            path.write_bytes(data)
        return path

    def delete(self, folder, file):
        path = self.out.joinpath(folder, file).resolve()
        if path.parent.parent != self.out.resolve() or not path.is_file():
            raise FileNotFoundError(f"{folder}/{file}")
        with self.lock:
            path.unlink()
            if not any(path.parent.iterdir()):
                path.parent.rmdir()


def create_app(store, labels, tags, samples, mask, detector):
    app = page_app("Entify collect", "collect")

    @app.get("/api/session")
    def session():
        return {
            "labels": labels, "counts": store.counts(), "samples": samples, "tags": tags,
            "mask": page_mask(mask), "output": str(store.out), "detect": detector is not None,
            "detectFrames": DETECT_FRAMES,
        }

    if detector:
        @app.post("/api/detect")
        async def detect(request: Request):
            image = await frame_from(request)
            return await run_in_threadpool(detector.detect, image)

    @app.post("/api/photos")
    async def save(request: Request, label: str = "", tags: str = ""):
        data = await read_body(request, MAX_PHOTO_BYTES)
        try:
            path = await run_in_threadpool(store.save, label, tags.split(","), data)
        except ValueError as error:
            raise HTTPException(400, str(error)) from None
        print(f"Saved {path.parent.name}/{path.name} ({len(data) / 1024:.0f} KB)")
        return {"folder": path.parent.name, "file": path.name, "counts": store.counts()}

    @app.delete("/api/photos/{folder}/{file}")
    def delete(folder: str, file: str):
        try:
            store.delete(folder, file)
        except FileNotFoundError:
            raise HTTPException(404, "no such photo") from None
        print(f"Deleted {folder}/{file}")
        return {"counts": store.counts()}

    return app



def read_file(kind, path, load, *args):
    """load(path, *args), its errors naming the file."""
    try:
        return load(path, *args)
    except (OSError, ValueError) as error:
        raise ValueError(f"{kind} {path}: {error}") from error


def run_collect(host, port, out, labels_file=None, tags_file=None, samples=5, mask_name=None, model_dir=None,
                confidence=0.85, cert_file=None, key_file=None):
    """Serves the photo page; raises ValueError for an unusable mask, tags or labels file."""
    mask = Mask.load(mask_name or DEFAULT_MASK)
    tags = read_file("tags file", tags_file, load_tags) if tags_file else {}
    labels = read_file("labels file", labels_file, load_labels, mask.split) if labels_file else []
    if labels:
        print(f"{len(labels)} labels to photograph")
    else:
        print("No labels file, labels can only be typed in")
    store = PhotoStore(out, tags, mask.split)
    detector = Detector.load(labels, mask, model_dir, confidence) if model_dir else None
    print(f"Mask {mask.name}; photos are saved to {store.out}")
    app = create_app(store, labels, tags, samples, mask, detector)
    serve_phone_page(app, "collect", host, port, cert_file, key_file)
