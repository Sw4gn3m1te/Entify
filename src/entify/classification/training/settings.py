from dataclasses import dataclass, field


@dataclass(frozen=True)
class Effects:
    """Strength of each random effect applied to the training images; 0 turns an effect off."""
    flip: bool = False
    rotate: float = 10.0
    shift: float = 0.05
    scale: float = 0.1
    perspective: float = 0.05
    brightness: float = 0.25
    contrast: float = 0.25
    warmth: float = 0.1
    blur: float = 1.5
    noise: float = 0.02
    jpeg_compress: int = 50


@dataclass(frozen=True)
class TrainSettings:
    height: int = 448
    width: int = 320
    batch: int = 128
    views: int = 20
    head_epochs: int = 4
    tune_epochs: int = 12
    head_lr: float = 3e-3
    backbone_lr: float = 3e-4
    tune_from_stage: int = 4
    label_smoothing: float = 0.1
    weight_decay: float = 1e-4
    seed: int = 0
    device: str = ""
    effects: Effects = field(default_factory=Effects)


def settings_from_dict(data):
    """TrainSettings from their asdict() form, as stored in a training checkpoint."""
    data = dict(data)
    effects = Effects(**data.pop("effects"))
    return TrainSettings(**data, effects=effects)
