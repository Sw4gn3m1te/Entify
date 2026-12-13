import json
import re
import threading
from datetime import datetime
from http import HTTPStatus
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from entify.classify.labels import folder_name, read_labels
from entify.classify.mask import DEFAULT_MASK, load_mask, page_mask
from entify.classify.paths import CLASSIFY_DIR
from entify.classify.recognize import Recognizer
from entify.classify.server import PageHandler, serve

DEFAULT_OUT = CLASSIFY_DIR / "photos"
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
    return sorted(read_labels(labels_file, split), key=str.casefold)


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


class PhotoStore:
    def __init__(self, out, tags, split):
        self.out = Path(out)
        self.split = split
        self.known_tags = {tag for values in tags.values() for tag in values}
        self.lock = threading.Lock()

    def counts(self):
        if not self.out.is_dir():
            return {}
        return {
            folder.name: sum(path.suffix.lower() in (".jpg", ".png", ".webp") for path in folder.iterdir())
            for folder in self.out.iterdir() if folder.is_dir()
        }

    def save(self, label, tags, data):
        folder = self.out / folder_name(label, self.split)
        suffix = photo_suffix(data)
        with self.lock:
            folder.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
            path = folder / f"{stamp}{tag_part(tags, self.known_tags)}{suffix}"
            path.write_bytes(data)
        return path

    def delete(self, folder, file):
        path = (self.out / folder / file).resolve()
        if path.parent.parent != self.out.resolve() or not path.is_file():
            raise FileNotFoundError(f"{folder}/{file}")
        with self.lock:
            path.unlink()
            if not any(path.parent.iterdir()):
                path.parent.rmdir()


def handler_class(store, labels, tags, samples, mask, detector):
    class CollectHandler(PageHandler):
        page = "collect"

        def session(self):
            return {
                "labels": labels, "counts": store.counts(), "samples": samples, "tags": tags,
                "mask": page_mask(mask), "output": str(store.out), "detect": detector is not None,
                "detectFrames": DETECT_FRAMES,
            }

        def do_POST(self):
            url = urlparse(self.path)
            if url.path == "/api/detect" and detector:
                return self.detect()
            if url.path != "/api/photos":
                return self.send_error(HTTPStatus.NOT_FOUND)
            data = self.read_body(MAX_PHOTO_BYTES)
            if data is None:
                return
            query = parse_qs(url.query)
            try:
                path = store.save(query.get("label", [""])[0], query.get("tags", [""])[0].split(","), data)
            except ValueError as error:
                return self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            print(f"Saved {path.parent.name}/{path.name} ({len(data) / 1024:.0f} KB)")
            self.send_json({"folder": path.parent.name, "file": path.name, "counts": store.counts()})

        def detect(self):
            image = self.read_frame_body()
            if image is not None:
                self.send_json(detector.detect(image))

        def do_DELETE(self):
            parts = urlparse(self.path).path.split("/")
            if len(parts) != 5 or parts[:3] != ["", "api", "photos"]:
                return self.send_error(HTTPStatus.NOT_FOUND)
            folder, file = unquote(parts[3]), unquote(parts[4])
            try:
                store.delete(folder, file)
            except FileNotFoundError:
                return self.send_json({"error": "no such photo"}, HTTPStatus.NOT_FOUND)
            print(f"Deleted {folder}/{file}")
            self.send_json({"counts": store.counts()})

    return CollectHandler


def load_detector(labels, mask, model_dir, confidence):
    """A Detector for the model, or None without one; raises ValueError without labels, IdentifyError for an
    unusable model."""
    if not model_dir:
        return None
    if not labels:
        raise ValueError("detecting needs the labels to detect, give them with --labels")
    from entify.classify.identify import Identifier

    identifier = Identifier(model_dir)
    listed = {label.casefold() for label in labels}
    unlisted = sum(label.casefold() not in listed for label in identifier.labels)
    print(f"Detecting with model {model_dir} (probability {confidence:.0%}+)"
          + (f", {unlisted} of its labels are not in the labels file and never detected" if unlisted else ""))
    if identifier.mask.name != mask.name:
        print(f"Note: the model was trained with mask {identifier.mask.name}, the page shows mask {mask.name}; "
              "the model crops the frame with its own mask")
    return Detector(Recognizer([identifier]), labels, mask.nothing, confidence)


def read_file(kind, path, load, *args):
    """load(path, *args), its errors naming the file."""
    try:
        return load(path, *args)
    except (OSError, ValueError) as error:
        raise ValueError(f"{kind} {path}: {error}") from error


def run_collect(host, port, out, labels_file=None, tags_file=None, samples=5, mask_name=None, model_dir=None,
                confidence=0.85, cert_file=None, key_file=None):
    """Serves the photo page; raises ValueError for an unusable mask, tags or labels file."""
    mask = load_mask(mask_name or DEFAULT_MASK)
    tags = read_file("tags file", tags_file, load_tags) if tags_file else {}
    labels = read_file("labels file", labels_file, load_labels, mask.split) if labels_file else []
    if labels:
        print(f"{len(labels)} labels to photograph")
    else:
        print("No labels file, labels can only be typed in")
    store = PhotoStore(out, tags, mask.split)
    detector = load_detector(labels, mask, model_dir, confidence)
    print(f"Mask {mask.name}; photos are saved to {store.out}")
    serve(handler_class(store, labels, tags, samples, mask, detector), host, port, cert_file, key_file)
