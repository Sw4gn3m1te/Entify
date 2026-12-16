import numpy as np
from tqdm import tqdm

from entify.detection.geometry import areas, intersection_areas, iou
from entify.detection.models import Detections

TILE_SIZE = 640
TILE_OVERLAP = 0.2
BORDER_MARGIN = 2
CONTAINED = 0.8
MIN_FRAGMENT_SHARE = 0.03


def get_tile_origin(length, size, step):
    if length <= size:
        return [0]
    return list(range(0, length - size, step)) + [length - size]


def compute_image_tiling(image, size=TILE_SIZE, overlap=TILE_OVERLAP):
    height, width = image.shape[:2]
    step = int(size * (1 - overlap))
    for y in get_tile_origin(height, size, step):
        for x in get_tile_origin(width, size, step):
            yield x, y, image[y:y + size, x:x + size]


def remove_tile_edge_boxes(detections, x, y, tile_shape, image_shape):
    tile_height, tile_width = tile_shape[:2]
    height, width = image_shape[:2]
    x1, y1, x2, y2 = detections.boxes.T
    # One bool per box, True if each tile side is an image border or the box is more than BORDER_MARGIN px from it
    keep = (
        ((x == 0) | (x1 > BORDER_MARGIN))
        & ((y == 0) | (y1 > BORDER_MARGIN))
        & ((x + tile_width >= width) | (x2 < tile_width - BORDER_MARGIN))
        & ((y + tile_height >= height) | (y2 < tile_height - BORDER_MARGIN))
    )
    return detections.where(keep)


def remove_redundant_boxes(detections, from_tiles, max_overlap):
    """removes duplicates (of two boxes remove the one with less confidence if overlapping more than max_overlap) 
    and tile boxes that are a subset of a larger box with the same label."""
    order = np.argsort(-detections.scores)
    keep = []
    while order.size:
        best, order = order[0], order[1:]
        keep.append(best)
        order = order[iou(detections.boxes[best], detections.boxes[order]) <= max_overlap]
    keep = np.array(keep, dtype=int)
    kept, from_tiles = detections.where(keep), from_tiles[keep]

    boxes, sizes = kept.boxes, areas(kept.boxes)
    is_fragment = np.zeros(len(boxes), dtype=bool)

    for i in np.flatnonzero(from_tiles):
        larger = (kept.labels == kept.labels[i]) & (sizes > sizes[i])
        contained = intersection_areas(boxes[i], boxes[larger]) / max(sizes[i], 1e-9) >= CONTAINED
        is_fragment[i] = np.any(contained & (sizes[i] / sizes[larger] >= MIN_FRAGMENT_SHARE))
    return kept.where(~is_fragment)


def detect_tiled(detector, image, max_overlap):
    """Detections of the whole image plus its overlapping tiles, for small objects in large images; images up to one
    tile in size are detected as a whole only."""
    if max(image.shape[:2]) <= TILE_SIZE:
        return detector.detect(image)
    parts = [detector.detect(image)]
    grid = list(compute_image_tiling(image))
    
    for x, y, tile in tqdm(grid, desc="tiles", unit="tile", leave=False, disable=None):
        found = remove_tile_edge_boxes(detector.detect(tile), x, y, tile.shape, image.shape)
        parts.append(found.shifted(x, y))
    combined = Detections.concatenate(parts)
    from_tiles = np.arange(len(combined.scores)) >= len(parts[0].scores)
    return remove_redundant_boxes(combined, from_tiles, max_overlap)
