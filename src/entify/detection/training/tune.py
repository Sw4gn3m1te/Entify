import json
import random
import re
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
from tqdm import tqdm

from entify.detection.annotation.store import ANNOTATIONS_FILE
from entify.detection.inference.pipeline import get_progress_bar
from entify.detection.models.loading import SETTINGS_FILE
from entify.formats.coco import COCO_CLASSES, read_coco
from entify.images import load_image, resize
from entify.storage import DATA_DIR, MODELS_DIR, get_next_numbered_dir

REPORT_FILE = "tune_report.md"


@dataclass
class TuneSettings:
    epochs: int = 5
    learning_rate: float = 1e-5
    freeze_backbone: bool = True
    mix_coco: int = 50
    check_coco: int = 20
    coco: Path = DATA_DIR.joinpath("coco_subset")
    val_split: float = 0.2
    seed: int = 0
    confidence: float = 0.5


class Sample:
    """One training image: its path and its objects as (category name, x1, y1, x2, y2) in image pixels.

    checked: the categories whose objects were all checked by a person, None if all of them were.
    """

    def __init__(self, path, objects, checked=None):
        self.path = Path(path)
        self.objects = objects
        self.checked = None if checked is None else frozenset(checked)

    def is_checked(self, category):
        return self.checked is None or category in self.checked


def checked_samples(check_dir):
    """Images that are fully checked, or checked for some categories (entify check -s).

    An object nobody marked would teach the model that it is background. On an image checked only for some
    categories, the objects of the other categories are therefore the model's own detections as the check saved
    them: pseudo-labels that keep the model as it was for those categories, while the checked ones are corrected.
    """
    coco, objects = read_coco(Path(check_dir).joinpath(ANNOTATIONS_FILE))
    return [
        Sample(image["file_name"], objects[image["id"]],
               None if image.get("entify_complete") else image.get("entify_checked"))
        for image in coco["images"] if image.get("entify_complete") or image.get("entify_checked")
    ]


def describe_checked(samples):
    """How many images are fully checked and how many only for some categories, e.g. '4 fully, 30 for person'."""
    groups = {}
    for sample in samples:
        key = "fully" if sample.checked is None else "for " + ", ".join(sorted(sample.checked))
        groups[key] = groups.get(key, 0) + 1
    return ", ".join(f"{count} {key}" for key, count in sorted(groups.items(), key=lambda item: item[0] != "fully"))


def coco_samples(dataset, count, seed, exclude=()):
    """Random images from a COCO-format dataset (data/coco_subset), mixed in so the model keeps the other categories.

    exclude: file names to leave out, e.g. the checked images, so none is trained on both your labels and COCO's.
    """
    dataset = Path(dataset)
    exclude = set(exclude)
    coco, objects = read_coco(dataset.joinpath("annotations.json"))
    images = sorted((image for image in coco["images"] if image["file_name"] not in exclude), key=lambda image: image["id"])
    random.Random(seed).shuffle(images)
    return [Sample(dataset.joinpath("images", image["file_name"]), objects[image["id"]]) for image in images[:count]]


def coco_mix(model, checked, settings):
    """COCO images (for training, for the before/after check), or two empty lists if none can be used."""
    if not (settings.mix_coco or settings.check_coco):
        return [], []
    if tuple(model.categories) != COCO_CLASSES:
        print("COCO images are not mixed in: the model does not use the COCO categories")
        return [], []
    if not settings.coco.joinpath("annotations.json").is_file():
        print(f"COCO images are not mixed in: {settings.coco} not found (python scripts/fetch_coco_subset.py)")
        return [], []
    wanted = settings.mix_coco + settings.check_coco
    coco = coco_samples(settings.coco, wanted, settings.seed, {sample.path.name for sample in checked})
    mix = settings.mix_coco
    if len(coco) < wanted:
        # The checked images are left out, so a small dataset may not have enough left: split what there is.
        mix = round(len(coco) * settings.mix_coco / wanted)
        print(f"Only {len(coco)} COCO images in {settings.coco} besides the checked ones: "
              f"{mix} mixed in, {len(coco) - mix} for the before/after check")
    return coco[:mix], coco[mix:]


def split(samples, val_share, seed):
    samples = list(samples)
    random.Random(seed).shuffle(samples)
    count = round(len(samples) * val_share) if len(samples) > 1 else 0
    return samples[count:], samples[:count]


def has_known_objects(sample, model):
    return any(name in model.label_of for name, *_ in sample.objects)


def training_example(sample, model):
    """Image resized to the model input and boxes as normalised (centre x, centre y, width, height).

    D-FINE's loss compares these directly with its predictions. The resize does not crop, so normalised coordinates
    are the same before and after it.
    """
    image = load_image(sample.path)
    height, width = image.shape[:2]
    x = resize(image, model.input_size).astype(np.float32)[None] / 255
    known = [item for item in sample.objects if item[0] in model.label_of]
    boxes = np.array(
        [[(x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height]
         for _, x1, y1, x2, y2 in known], dtype=np.float32,
    ).reshape(1, -1, 4)
    labels = np.array([model.label_of[name] for name, *_ in known], dtype=np.int32).reshape(1, -1)
    return x, {"boxes": np.clip(boxes, 0, 1), "labels": labels}


def dataset(samples, model, seed):
    import tensorflow as tf

    def generate():
        order = list(samples)
        random.Random(seed).shuffle(order)
        for sample in order:
            x, y = training_example(sample, model)
            if y["labels"].size:
                yield x, y

    height, width = model.input_size
    signature = (
        tf.TensorSpec((1, height, width, 3), tf.float32),
        {"boxes": tf.TensorSpec((1, None, 4), tf.float32), "labels": tf.TensorSpec((1, None), tf.int32)},
    )
    return tf.data.Dataset.from_generator(generate, output_signature=signature)


def get_next_tuned_dir(name):
    base = re.sub(r"(_v\d+|_ft\d+)+$", "", Path(name).name)
    return get_next_numbered_dir(MODELS_DIR, f"{base}_ft")


def progress_bar(steps):
    """Keras callback with a tqdm bar per epoch and the loss."""
    import keras

    class ProgressBar(keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self.bar = tqdm(total=steps, desc=f"epoch {epoch + 1}", unit="img")

        def on_train_batch_end(self, batch, logs=None):
            self.bar.update(1)
            self.bar.set_postfix(loss=f"{(logs or {}).get('loss', float('nan')):.3f}")

        def on_epoch_end(self, epoch, logs=None):
            self.bar.close()

    return ProgressBar()


def tune(model, train, epochs, learning_rate, freeze_backbone, seed):
    """Fine-tune a KerasDetector in place on the training samples."""
    import keras

    steps = sum(has_known_objects(sample, model) for sample in train)
    task = model.task
    keras.utils.set_random_seed(seed)
    task.backbone.backbone.trainable = not freeze_backbone
    # With one image per step, batch normalisation would replace its pretrained statistics with those of single
    # images. Frozen BatchNormalization layers run in inference mode and keep them.
    batch_norms = [layer for layer in task._flatten_layers() if isinstance(layer, keras.layers.BatchNormalization)]
    for layer in batch_norms:
        layer.trainable = False
    preprocessor, task.preprocessor = task.preprocessor, None
    try:
        # D-FINE overrides compute_loss(), which Keras calls during fit(); compile() only needs the optimizer.
        task.compile(optimizer=keras.optimizers.Adam(learning_rate, clipnorm=0.1))
        data = dataset(train, model, seed)
        history = task.fit(data.repeat(epochs), epochs=epochs, steps_per_epoch=steps, verbose=0,
                           callbacks=[progress_bar(steps)])
    finally:
        task.preprocessor = preprocessor
        task.backbone.backbone.trainable = True
        for layer in batch_norms:
            layer.trainable = True
    return [float(loss) for loss in history.history["loss"]]


def save_tuned(model, out_dir, settings):
    model.restore_decoder()
    model.task.save_to_preset(str(out_dir))
    model.configure_decoder()
    settings = {"labels": list(model.categories), "created": date.today().isoformat(), **settings}
    Path(out_dir).joinpath(SETTINGS_FILE).write_text(json.dumps(settings, indent=2), encoding="utf-8")


def ground_truth_pairs(samples):
    # Only checked categories: pseudo-labels are the model's own detections and would make it look better than it is.
    return [(sample.path.name, name) for sample in samples for name, *_ in sample.objects if sample.is_checked(name)]


def count_accuracy(model, find, samples, confidence):
    from entify.detection.inference import comparison

    predictions = {}
    for sample in get_progress_bar(samples):
        detections = find(load_image(sample.path))
        # On images checked only for some categories, only those are counted (the others are not ground truth).
        if sample.checked is not None:
            detections = detections.where(np.isin(detections.labels,
                                                  [model.label_of[name] for name in sample.checked]))
        predictions[sample.path.name] = detections
    summary, *_ = comparison.compute_count_comparison(ground_truth_pairs(samples), predictions, [confidence],
                                                      model.categories)
    row = summary.iloc[0]
    return {
        "images": len(samples), "true": int(row["true objects"]), "predicted": int(row["predicted objects"]),
        "mae": float(row["mean absolute error per image"]),
    }


def fine_tune(model, check_dir, checked, settings, open_model, finder, out_dir=None):
    """Fine-tunes a detector on the checked samples of an entify check folder and compares its counting accuracy
    before and after. open_model(path) loads the saved model, finder(model) gives its find(image). Returns the
    folder of the new model and the report."""
    if model.kind != "boxes":
        raise ValueError("fine-tuning is only supported for object detectors")

    checked_train, checked_held_out = split(checked, settings.val_split, settings.seed)
    coco_train, coco_check = coco_mix(model, checked, settings)
    train = checked_train + coco_train
    if not any(has_known_objects(sample, model) for sample in train):
        raise ValueError("no training image has an object of the model's categories")
    print(f"Training on {len(checked_train)} checked ({describe_checked(checked_train)}) and "
          f"{len(coco_train)} COCO images, testing on {len(checked_held_out)} held-out checked and "
          f"{len(coco_check)} COCO images")
    if any(sample.checked is not None for sample in checked):
        print("Images checked only for some categories keep the model's own detections for the other categories")

    checks = [
        ("checked images, used for training", checked_train),
        ("checked images, held out", checked_held_out),
        ("COCO images, held out", coco_check),
    ]
    checks = [(name, samples) for name, samples in checks if samples]
    print("\nCounting accuracy before fine-tuning")
    find = finder(model)
    before = {name: count_accuracy(model, find, samples, settings.confidence) for name, samples in checks}

    print(f"\nFine-tuning for {settings.epochs} epochs")
    started = time.perf_counter()
    losses = tune(model, train, settings.epochs, settings.learning_rate, settings.freeze_backbone, settings.seed)
    minutes = (time.perf_counter() - started) / 60

    out_dir = Path(out_dir or get_next_tuned_dir(model.name))
    save_tuned(model, out_dir, {
        "base_model": model.name,
        "training": {
            "check": str(check_dir), "checked_images": len(checked_train), "coco_images": len(coco_train),
            "checked_scope": describe_checked(checked_train),
            "epochs": settings.epochs, "learning_rate": settings.learning_rate,
            "backbone_frozen": settings.freeze_backbone, "seed": settings.seed, "loss_per_epoch": losses,
            # Every image the model saw in training or the check, so benchmarks can leave them out.
            "images": {
                "train": [str(sample.path.resolve()) for sample in train],
                "check": [str(sample.path.resolve()) for sample in checked_held_out + coco_check],
            },
        },
    })
    print(f"\nSaved to {out_dir}. Counting accuracy after fine-tuning (model loaded from there)")
    tuned = open_model(out_dir)
    find = finder(tuned)
    after = {name: count_accuracy(tuned, find, samples, settings.confidence) for name, samples in checks}

    report = tune_report(model.name, out_dir, settings, before, after, losses, minutes, describe_checked(checked))
    out_dir.joinpath(REPORT_FILE).write_text(report, encoding="utf-8")
    return out_dir, report


def tune_report(base, out_dir, settings, before, after, losses, minutes, checked):
    lines = [
        f"# Fine-tuning {Path(base).name}",
        "",
        f"New model: `{out_dir}`. Use it with `-m {out_dir}`.",
        "",
        f"Epochs: {settings.epochs}, learning rate: {settings.learning_rate}, "
        f"backbone {'frozen' if settings.freeze_backbone else 'trained'}, seed: {settings.seed}, "
        f"training time: {minutes:.1f} min.",
        f"Loss per epoch: {', '.join(f'{loss:.3f}' for loss in losses)}.",
        f"Checked images: {checked}.",
        "",
        f"Counting accuracy at confidence {settings.confidence}:",
        "",
        "| Images | Count | True objects | Predicted before | Predicted after | MAE per image before | MAE per image after |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in before:
        b, a = before[name], after[name]
        lines.append(f"| {name} | {b['images']} | {b['true']} | {b['predicted']} | {a['predicted']} "
                     f"| {b['mae']:.2f} | {a['mae']:.2f} |")
    lines += ["", "MAE: mean absolute counting error per image, lower is better. On images checked only for some "
              "categories, only those categories are counted."]
    return "\n".join(lines) + "\n"
