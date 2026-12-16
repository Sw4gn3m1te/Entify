"""Masks: the guide drawn over the camera, and the crop the model gets, for one kind of object.

A mask is a JSON file, built in under masks/ or given as a path:

    {
      "description": "Playing and trading cards held flat in front of the camera",
      "overlay": {"shape": "rounded", "aspect": "63:88", "fill": 0.8, "radius": 0.04},
      "margin": 0.1,
      "size": "448x320",
      "nothing": "_no card",
      "split": " // ",
      "text": {"title": "Card photos", "label": "Card name", "nothing": "No card"}
    }

overlay.shape is rect, rounded, ellipse or none (the whole frame). aspect is the overlay's width:height, fill the
largest share of the frame's width and height it takes, radius the corner radius of a rounded overlay as a share of
its size. The crop is the overlay's bounding box plus margin (a share of its width and height) on each side. size is
the default model input HxW. nothing is the label of photos without an object. split is optional: a label is saved in
the folder of its part before split (" // " saves "Fire // Ice" as "Fire").
"""
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

MASKS_DIR = Path(__file__).parent.joinpath("masks")
DEFAULT_MASK = "cards"
SHAPES = ("rect", "rounded", "ellipse", "none")
SIZE_STEP = 32
TEXT_KEYS = ("title", "label", "nothing")


@dataclass(frozen=True)
class Mask:
    name: str
    description: str
    shape: str
    aspect: float = 1.0
    fill: float = 1.0
    radius: float = 0.0
    margin: float = 0.0
    size: tuple = (320, 320)
    nothing: str = "_none"
    split: str = ""
    text: dict = field(default_factory=dict)

    @property
    def whole_frame(self):
        return self.shape == "none"

    @classmethod
    def from_dict(cls, data, name):
        """From the content of a mask file; raises ValueError for invalid content."""
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        overlay = data.get("overlay", {})
        if not isinstance(overlay, dict):
            raise ValueError("overlay must be an object")
        shape = overlay.get("shape")
        if shape not in SHAPES:
            raise ValueError(f"overlay.shape must be one of {', '.join(SHAPES)}")
        text = data.get("text", {})
        if not isinstance(text, dict) or not all(isinstance(text.get(key, ""), str) for key in TEXT_KEYS):
            raise ValueError(f"text must be an object of strings ({', '.join(TEXT_KEYS)})")
        nothing = data.get("nothing", "_none")
        split = data.get("split", "")
        if not isinstance(nothing, str) or not nothing.strip() or not isinstance(split, str):
            raise ValueError("nothing must be a label and split a string")
        geometry = {}
        if shape != "none":
            geometry = {
                "aspect": parse_aspect(overlay.get("aspect")),
                "fill": share(overlay.get("fill", 0.8), "overlay.fill", 0.05),
                "radius": share(overlay.get("radius", 0.0), "overlay.radius", high=0.5),
                "margin": share(data.get("margin", 0.0), "margin"),
            }
        return cls(name=name, description=str(data.get("description", "")), shape=shape,
                   size=parse_size(data.get("size", "320x320")), nothing=nothing.strip(), split=split,
                   text={key: text.get(key, "") for key in TEXT_KEYS}, **geometry)

    @classmethod
    def load(cls, name_or_path):
        """A built-in mask by name, or a mask file by path; raises ValueError if it is unknown or invalid."""
        path = Path(name_or_path)
        if path.suffix.lower() != ".json":
            builtin = get_builtin_masks()
            if str(name_or_path) not in builtin:
                raise ValueError(f"unknown mask {name_or_path!r}, built in are {', '.join(builtin)} "
                                 "(or give the path of a mask file)")
            path = MASKS_DIR.joinpath(f"{name_or_path}.json")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except OSError as error:
            raise ValueError(f"mask file {path}: {error.strerror or error}") from error
        except ValueError as error:
            raise ValueError(f"mask file {path}: {error}") from error
        try:
            return cls.from_dict(data, path.stem)
        except ValueError as error:
            raise ValueError(f"mask file {path}: {error}") from error

    @classmethod
    def from_stored(cls, data):
        """From to_dict()'s output; None, as in models and training states of entify 0.6, is the card mask
        all of them used."""
        if data is None:
            return cls.load(DEFAULT_MASK)
        if not isinstance(data, dict):
            raise ValueError("the stored mask is not an object")
        return cls.from_dict(data, data.get("name", "custom"))

    def to_dict(self):
        """As stored in classes.json and in training checkpoints, readable with from_dict."""
        data = {"name": self.name, "description": self.description, "overlay": {"shape": self.shape},
                "size": f"{self.size[0]}x{self.size[1]}", "nothing": self.nothing, "split": self.split,
                "text": dict(self.text)}
        if not self.whole_frame:
            data["overlay"].update(aspect=f"{self.aspect}:1", fill=self.fill, radius=self.radius)
            data["margin"] = self.margin
        return data


def get_builtin_masks():
    return sorted(path.stem for path in MASKS_DIR.glob("*.json"))


def parse_size(text):
    """A size like 448x320 as (height, width), both multiples of 32."""
    try:
        height, width = (int(value) for value in str(text).lower().split("x"))
    except ValueError:
        raise ValueError(f"{text} is not a size like 448x320") from None
    if height <= 0 or width <= 0 or height % SIZE_STEP or width % SIZE_STEP:
        raise ValueError(f"{text}: height and width must be positive multiples of {SIZE_STEP}")
    return height, width


def parse_aspect(text):
    try:
        width, height = (float(value) for value in str(text).split(":"))
    except ValueError:
        raise ValueError(f"aspect {text} is not like 63:88 (width:height)") from None
    if width <= 0 or height <= 0:
        raise ValueError(f"aspect {text} must be positive")
    return width / height


def share(value, name, low=0.0, high=1.0):
    if not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{name} must be a number from {low} to {high}")
    return float(value)






def page_mask(mask):
    """What the camera pages need to draw the overlay and name things."""
    fields = asdict(mask)
    return {key: fields[key] for key in ("name", "shape", "aspect", "fill", "radius", "nothing", "split", "text")}


def overlay_rect(mask, width, height):
    """The overlay in a frame of width x height as (x, y, w, h), centered, or the whole frame for shape none."""
    if mask.whole_frame:
        return 0.0, 0.0, float(width), float(height)
    h = height * mask.fill
    w = h * mask.aspect
    if w > width * mask.fill:
        w = width * mask.fill
        h = w / mask.aspect
    return (width - w) / 2, (height - h) / 2, w, h


def crop_box(mask, width, height):
    """The region of a frame the model gets: the overlay's bounding box plus the margin, within the frame."""
    x, y, w, h = overlay_rect(mask, width, height)
    margin_x, margin_y = w * mask.margin, h * mask.margin
    return (max(0, round(x - margin_x)), max(0, round(y - margin_y)),
            min(width, round(x + w + margin_x)), min(height, round(y + h + margin_y)))
