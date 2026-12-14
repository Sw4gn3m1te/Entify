from .base import Detections, EntityModel
from .labels import COCO_CLASSES
from .loading import DEFAULT_MODEL, ModelError, load_model

__all__ = ["COCO_CLASSES", "DEFAULT_MODEL", "Detections", "EntityModel", "ModelError", "load_model"]
