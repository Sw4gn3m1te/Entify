"""Python port of the cube app's current scan matcher (web/src/lib/scan.ts and scanCamera.ts).

The app compares the art box of the camera frame with the art boxes of the cube's card images: a coarse grid in
luminance and two opponent-color channels, each normalized, compared by weighted correlation over 27 slightly
shifted and scaled card positions. Names and constants follow the TypeScript source.
"""
from dataclasses import dataclass

import numpy as np
from PIL import Image

CARD_RATIO = 63 / 88
REF_WIDTH = 200
ART = (0.15, 0.15, 0.7, 0.35)
GRID_W = 18
GRID_H = 12
CELLS = GRID_W * GRID_H
SUB = 4
FLOOR = (10, 8, 8)
CHROMA_WEIGHT = 0.5
MATCH_SCORE = 0.5
MATCH_MARGIN = 0.1
SEARCH_MARGIN = 0.1
GUIDE_FILL = 0.8
QUANT = 32
CANDIDATE_SCALES = (0.94, 1, 1.06)
CANDIDATE_SHIFTS = (-0.04, 0, 0.04)
# The app draws with canvas smoothing quality "high"; PIL's antialiased bicubic stands in for it.
RESAMPLING = Image.Resampling.BICUBIC


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    w: float
    h: float


@dataclass(frozen=True)
class Ref:
    class_index: int
    oracle_id: str
    vec: np.ndarray


def js_round(values):
    # JavaScript's Math.round rounds halves up, numpy's round rounds them to even.
    return np.floor(np.asarray(values) + 0.5).astype(int)


def guide_rect(width, height, fill=GUIDE_FILL):
    h = height * fill
    w = h * CARD_RATIO
    if w > width * fill:
        w = width * fill
        h = w / CARD_RATIO
    return Rect((width - w) / 2, (height - h) / 2, w, h)


def candidate_rects(card):
    rects = []
    for scale in CANDIDATE_SCALES:
        w, h = card.w * scale, card.h * scale
        for dy in CANDIDATE_SHIFTS:
            for dx in CANDIDATE_SHIFTS:
                rects.append(Rect(card.x + (card.w - w) / 2 + dx * card.w, card.y + (card.h - h) / 2 + dy * card.h,
                                  w, h))
    return rects


def describe(pixels, card):
    height, width = pixels.shape[:2]
    ax = card.x + ART[0] * card.w
    ay = card.y + ART[1] * card.h
    cell_w = ART[2] * card.w / GRID_W
    cell_h = ART[3] * card.h / GRID_H
    samples = (np.arange(SUB) + 0.5) / SUB
    xs = np.clip(js_round(ax + (np.arange(GRID_W)[:, None] + samples) * cell_w), 0, width - 1)
    ys = np.clip(js_round(ay + (np.arange(GRID_H)[:, None] + samples) * cell_h), 0, height - 1)
    sampled = pixels[ys.reshape(-1)[:, None], xs.reshape(-1)[None, :]].astype(np.float64)
    cells = sampled.reshape(GRID_H, SUB, GRID_W, SUB, 3).mean(axis=(1, 3)).reshape(CELLS, 3)
    r, g, b = cells[:, 0], cells[:, 1], cells[:, 2]
    channels = [(r + g + b) / 3, r - g, (r + g) / 2 - b]
    out = []
    for channel, floor in zip(channels, FLOOR):
        spread = max(np.sqrt(((channel - channel.mean()) ** 2).mean()), floor)
        out.append((channel - channel.mean()) / spread)
    return np.concatenate(out).astype(np.float32)


def quantize(vec):
    return np.clip(js_round(vec * QUANT), -127, 127).astype(np.int8).astype(np.float32) / QUANT


def similarity(probes, refs):
    luminance = probes[:, :CELLS] @ refs[:, :CELLS].T
    chroma = probes[:, CELLS:] @ refs[:, CELLS:].T
    return (luminance / CELLS + CHROMA_WEIGHT * chroma / CELLS) / (1 + 2 * CHROMA_WEIGHT)


def rank_matches(probes, refs):
    scores = similarity(np.stack(probes), np.stack([ref.vec for ref in refs])).max(axis=0)
    best = {}
    for score, ref in zip(scores, refs):
        if ref.oracle_id not in best or score > best[ref.oracle_id][0]:
            best[ref.oracle_id] = (float(score), ref)
    return sorted(best.values(), key=lambda item: -item[0])


def confident(ranked):
    if not ranked:
        return False
    second = ranked[1][0] if len(ranked) > 1 else 0
    return ranked[0][0] >= MATCH_SCORE and ranked[0][0] - second >= MATCH_MARGIN


def scaled(image, width, height):
    return np.asarray(image.convert("RGB").resize((width, height), RESAMPLING))


def reference(image, class_index, oracle_id):
    width, height = REF_WIDTH, round(REF_WIDTH / CARD_RATIO)
    return Ref(class_index, oracle_id, quantize(describe(scaled(image, width, height), Rect(0, 0, width, height))))


def scan_crop(image, guide):
    """The app's FrameScanner.scan: the guide plus SEARCH_MARGIN around it, scaled so the guide is REF_WIDTH wide.

    Returns the scaled crop and the guide inside it."""
    scale = REF_WIDTH / guide.w
    sx = max(0.0, guide.x - guide.w * SEARCH_MARGIN)
    sy = max(0.0, guide.y - guide.h * SEARCH_MARGIN)
    sw = min(image.width, guide.x + guide.w * (1 + SEARCH_MARGIN)) - sx
    sh = min(image.height, guide.y + guide.h * (1 + SEARCH_MARGIN)) - sy
    width, height = int(js_round(sw * scale)), int(js_round(sh * scale))
    pixels = np.asarray(image.convert("RGB").resize((width, height), RESAMPLING, box=(sx, sy, sx + sw, sy + sh)))
    card = Rect((guide.x - sx) * scale, (guide.y - sy) * scale, guide.w * scale, guide.h * scale)
    return pixels, card


def scan(image, refs, guide):
    pixels, card = scan_crop(image, guide)
    return rank_matches([describe(pixels, rect) for rect in candidate_rects(card)], refs)
