import numpy as np
from tqdm import tqdm

from entify.images import load_image


def get_progress_bar(items):
    # One bar over all images, hidden for a single image and when the output is not a terminal.
    return tqdm(items, desc="images", unit="img", disable=None if len(items) > 1 else True)


def sharpen_image(image, amount=1.0, radius=2.0):
    """The image with an unsharp mask applied."""
    from scipy.ndimage import gaussian_filter

    original = image.astype(np.float32)
    blurred = gaussian_filter(original, sigma=(radius, radius, 0))
    return np.clip(original + amount * (original - blurred), 0, 255).astype(np.uint8)


def make_find_function(model, tile=False, overlap=0.5, sharpen=None):
    """find(image) -> Detections of the model, optionally on a sharpened image and in tiles."""
    from .tiling import detect_tiled

    def find(image):
        if sharpen:
            image = sharpen_image(image, sharpen)
        return detect_tiled(model, image, overlap) if tile else model.detect(image)

    return find


def counts_by_threshold(detections, thresholds):
    # The model runs once at the lowest threshold; higher thresholds only filter the stored scores.
    return ", ".join(f"{int((detections.scores >= threshold).sum())} at {threshold:.2f}" for threshold in thresholds)


def predict_dataset(find, dataset, files, thresholds):
    """Detections per file name of the images in dataset/images."""
    predictions = {}
    for n, name in enumerate(get_progress_bar(files), 1):
        predictions[name] = find(load_image(dataset.joinpath("images", name)))
        tqdm.write(f"[{n}/{len(files)}] {name}: {counts_by_threshold(predictions[name], thresholds)}")
    return predictions


def get_detection_counts(results, class_names):
    import pandas as pd

    rows = [
        (image_name, class_names[label])
        for image_name, detections in results.items()
        for label in detections.labels
    ]
    detections = pd.DataFrame(rows, columns=["image", "category"])
    counts = detections.value_counts().rename("count").reset_index()
    return counts.sort_values(["image", "count"], ascending=[True, False], ignore_index=True)


def process_images(find, paths, categories, handle_image):
    """Counts per image and category; handle_image(path, image, detections) returns the line printed per image."""

    results = {}
    for n, path in enumerate(get_progress_bar(paths), 1):
        image = load_image(path)
        results[path.name] = find(image)
        tqdm.write(f"[{n}/{len(paths)}] {path.name}: {handle_image(path, image, results[path.name])}")
    return get_detection_counts(results, categories)
