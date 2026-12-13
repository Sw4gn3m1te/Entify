from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BN_EPS = 1e-3
FEATURES = 1280
EMBED_DIM = 256
LOGIT_SCALE = 30.0
SIZE_STEP = 32

# Stages of EfficientNet-Lite0: (repeats, kernel, stride, expansion, output channels).
LITE0_STAGES = [
    (1, 3, 1, 1, 16),
    (2, 3, 2, 6, 24),
    (2, 5, 2, 6, 40),
    (3, 3, 2, 6, 80),
    (3, 5, 1, 6, 112),
    (4, 5, 2, 6, 192),
    (1, 3, 1, 6, 320),
]
STEM_CHANNELS = 32


def check_size(height, width):
    if height % SIZE_STEP or width % SIZE_STEP:
        raise ValueError(f"input size {height}x{width} must be a multiple of {SIZE_STEP}")


class SameConv(nn.Conv2d):
    # The base model was trained in timm's TensorFlow port, whose stride-2 convolutions pad asymmetrically
    # (less on the top/left). For inputs that are multiples of 32 every stride-2 input is even, so the
    # padding is fixed and can be a constant pad instead of being computed from the input size.
    def __init__(self, in_channels, out_channels, kernel, stride=1, groups=1):
        super().__init__(in_channels, out_channels, kernel, stride, padding=0 if stride > 1 else kernel // 2,
                         groups=groups, bias=False)
        before = (kernel - stride) // 2
        self.pad = (before, kernel - stride - before) * 2 if stride > 1 else None

    def forward(self, x):
        if self.pad:
            x = F.pad(x, self.pad)
        return super().forward(x)


def norm(channels):
    return nn.BatchNorm2d(channels, eps=BN_EPS)


class DepthwiseSeparable(nn.Module):
    def __init__(self, channels, out_channels, kernel, stride):
        super().__init__()
        self.conv_dw = SameConv(channels, channels, kernel, stride, groups=channels)
        self.bn1 = norm(channels)
        self.conv_pw = SameConv(channels, out_channels, 1)
        self.bn2 = norm(out_channels)
        self.skip = stride == 1 and channels == out_channels

    def forward(self, x):
        y = F.relu6(self.bn1(self.conv_dw(x)))
        y = self.bn2(self.conv_pw(y))
        return x + y if self.skip else y


class InvertedResidual(nn.Module):
    def __init__(self, channels, out_channels, kernel, stride, expansion):
        super().__init__()
        hidden = channels * expansion
        self.conv_pw = SameConv(channels, hidden, 1)
        self.bn1 = norm(hidden)
        self.conv_dw = SameConv(hidden, hidden, kernel, stride, groups=hidden)
        self.bn2 = norm(hidden)
        self.conv_pwl = SameConv(hidden, out_channels, 1)
        self.bn3 = norm(out_channels)
        self.skip = stride == 1 and channels == out_channels

    def forward(self, x):
        y = F.relu6(self.bn1(self.conv_pw(x)))
        y = F.relu6(self.bn2(self.conv_dw(y)))
        y = self.bn3(self.conv_pwl(y))
        return x + y if self.skip else y


class EfficientNetLite0(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_stem = SameConv(3, STEM_CHANNELS, 3, 2)
        self.bn1 = norm(STEM_CHANNELS)
        channels = STEM_CHANNELS
        stages = []
        for repeats, kernel, stride, expansion, out_channels in LITE0_STAGES:
            blocks = []
            for index in range(repeats):
                block_stride = stride if index == 0 else 1
                if expansion == 1:
                    blocks.append(DepthwiseSeparable(channels, out_channels, kernel, block_stride))
                else:
                    blocks.append(InvertedResidual(channels, out_channels, kernel, block_stride, expansion))
                channels = out_channels
            stages.append(nn.Sequential(*blocks))
        self.blocks = nn.Sequential(*stages)
        self.conv_head = SameConv(channels, FEATURES, 1)
        self.bn2 = norm(FEATURES)

    def forward(self, x):
        x = F.relu6(self.bn1(self.conv_stem(x)))
        x = self.blocks(x)
        x = F.relu6(self.bn2(self.conv_head(x)))
        return x.mean(dim=(2, 3))


class Classifier(nn.Module):
    """EfficientNet-Lite0 and the base model's embedding neck, followed by a cosine softmax head.

    Takes RGB images in [0, 1] (N x 3 x H x W) and returns one logit per class.
    """

    def __init__(self, classes):
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.backbone = EfficientNetLite0()
        self.neck = nn.Sequential(
            nn.BatchNorm1d(FEATURES),
            nn.Linear(FEATURES, EMBED_DIM, bias=False),
            nn.BatchNorm1d(EMBED_DIM),
        )
        self.head = nn.Parameter(F.normalize(torch.randn(classes, EMBED_DIM), dim=1))

    def embed(self, images):
        features = self.backbone((images - self.mean) / self.std)
        return F.normalize(self.neck(features), dim=1)

    def forward(self, images):
        return LOGIT_SCALE * self.embed(images) @ F.normalize(self.head, dim=1).t()

    def set_prototypes(self, embeddings):
        with torch.no_grad():
            self.head.copy_(F.normalize(embeddings, dim=1))

    def backbone_parameters(self, from_stage):
        modules = [self.backbone.blocks[index] for index in range(from_stage, len(self.backbone.blocks))]
        modules += [self.backbone.conv_head, self.backbone.bn2]
        return [parameter for module in modules for parameter in module.parameters()]

    def head_parameters(self):
        return [*self.neck.parameters(), self.head]


def base_weights(checkpoint):
    """The weights of a base model file: a training checkpoint with a backbone_neck dict (EfficientNet-Lite0 and
    embedding neck), a state dict of EfficientNet-Lite0 alone (such as timm's tf_efficientnet_lite0, .pt or
    .safetensors), or the model.pt of an entify learn model."""
    path = Path(checkpoint)
    if path.suffix.lower() == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ModuleNotFoundError as error:
            raise ValueError(f"{path}: reading .safetensors files needs the safetensors package") from error
        state = load_file(str(path))
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f"{path} holds no state dict")
    for key in ("backbone_neck", "state_dict", "model"):
        if isinstance(state.get(key), dict):
            state = state[key]
            break
    if not any(key.startswith("backbone.") for key in state):
        # EfficientNet-Lite0 alone, with the module names of timm, which this model's backbone follows.
        state = {f"backbone.{key}": value for key, value in state.items() if not key.startswith("classifier.")}
    # The class layer and the normalization constants belong to the new model.
    return {key: value for key, value in state.items() if key not in ("head", "mean", "std")}


def load_base(model, checkpoint):
    """Loads a base model's weights; without an embedding neck the neck starts fresh. Returns whether it had one."""
    try:
        missing, unexpected = model.load_state_dict(base_weights(checkpoint), strict=False)
    except RuntimeError as error:
        raise ValueError(f"{checkpoint} is no EfficientNet-Lite0 base model: {error}") from error
    missing = [key for key in missing if key not in ("mean", "std", "head")]
    fresh_neck = [key for key in missing if key.startswith("neck.")]
    missing = [key for key in missing if not key.startswith("neck.")]
    if missing or unexpected:
        raise ValueError(f"{checkpoint} is no EfficientNet-Lite0 base model: missing {missing[:5]}, "
                         f"unexpected {unexpected[:5]}")
    return not fresh_neck
