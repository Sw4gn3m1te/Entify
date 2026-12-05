from dataclasses import dataclass


@dataclass
class TrainSettings:
    height: int = 448
    width: int = 320
    batch: int = 128
    steps: int = 100
    head_epochs: int = 4
    tune_epochs: int = 12
    head_lr: float = 3e-3
    backbone_lr: float = 3e-4
    tune_from_stage: int = 4
    label_smoothing: float = 0.1
    weight_decay: float = 1e-4
    seed: int = 0
    device: str = ""
