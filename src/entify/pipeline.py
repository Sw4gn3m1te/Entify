from tqdm import tqdm

from entify.images import load_image


def progress(items):
    # One bar over all images, hidden for a single image and when the output is not a terminal.
    return tqdm(items, desc="images", unit="img", disable=None if len(items) > 1 else True)


def object_finder(model, tile=False, overlap=0.5, sharpen=None):
    """find(image) -> Detections of the model, optionally on a sharpened image and in tiles."""
    from entify.sharpening import sharpen as sharpened
    from entify.tiling import detect_tiled

    def find(image):
        if sharpen:
            image = sharpened(image, sharpen)
        return detect_tiled(model, image, overlap) if tile else model.detect(image)

    return find


def counts_by_threshold(detections, thresholds):
    # The model runs once at the lowest threshold; higher thresholds only filter the stored scores.
    return ", ".join(f"{int((detections.scores >= threshold).sum())} at {threshold:.2f}" for threshold in thresholds)


def predict_dataset(find, dataset, files, thresholds):
    """Detections per file name of the images in dataset/images."""
    predictions = {}
    for n, name in enumerate(progress(files), 1):
        predictions[name] = find(load_image(dataset / "images" / name))
        tqdm.write(f"[{n}/{len(files)}] {name}: {counts_by_threshold(predictions[name], thresholds)}")
    return predictions


def process_images(find, paths, categories, handle_image):
    """Counts per image and category; handle_image(path, image, detections) returns the line printed per image."""
    from entify.counting import count_by_category

    results = {}
    for n, path in enumerate(progress(paths), 1):
        image = load_image(path)
        results[path.name] = find(image)
        tqdm.write(f"[{n}/{len(paths)}] {path.name}: {handle_image(path, image, results[path.name])}")
    return count_by_category(results, categories)
