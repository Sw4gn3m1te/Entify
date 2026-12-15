import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import torch

from entify.classification.labels import is_cropped, labelled_images, read_label_csv
from entify.classification.mask import DEFAULT_MASK, Mask, load_mask, mask_to_dict, stored_mask
from entify.storage import MODELS_DIR, get_next_numbered_dir

from .augment import ImageAugmenter
from .export import export_model, measure_files
from .settings import Effects, TrainSettings, settings_from_dict
from .train import Checkpoint, ClassSampler, image_tensors, pick_device, read_training_state, train

MIN_INT8_AGREEMENT = 0.98
EFFECT_NAMES = {item.name for item in fields(Effects)}


def listing(names, limit=10):
    shown = ", ".join(names[:limit])
    return shown + (f" and {len(names) - limit} more" if len(names) > limit else "")


def training_images(labels_file, training_dir, skip_no_data, split):
    """The labelled training images; labels without images stop the run unless skip_no_data leaves them out."""
    try:
        labels = read_label_csv(labels_file, split)
    except ValueError as error:
        raise ValueError(f"{labels_file}: {error}") from error
    data = labelled_images(labels, training_dir, split)
    if data.empty and not skip_no_data:
        raise ValueError(f"no images in {training_dir} for {len(data.empty)} of the labels: {listing(data.empty)} "
                         "(add images, or leave them out with --skip-no-data)")
    if data.empty:
        print(f"Left out, no images: {listing(data.empty)}")
        skipped = data.empty
        data = labelled_images([label for label in labels if label not in skipped], training_dir, split)
        data.empty = skipped
    if not data.paths:
        raise ValueError(f"no images for any label in {training_dir}")
    return data


def warn_unlisted(data, folder):
    if data.unlisted:
        print(f"Ignored, not in the labels: {listing(data.unlisted)} (folders in {folder})")


def with_options(settings, options):
    """settings with the given options (TrainSettings and Effects fields by name) changed."""
    effects = replace(settings.effects, **{key: value for key, value in options.items() if key in EFFECT_NAMES})
    return replace(settings, effects=effects,
                   **{key: value for key, value in options.items() if key not in EFFECT_NAMES})


def flat(settings):
    values = asdict(settings)
    return {**values.pop("effects"), **values}


def run_identity(settings, mask, data, base):
    """What a run was started from, saved with its training state."""
    return {"settings": asdict(settings), "mask": mask_to_dict(mask), "labels": list(data.labels),
            "images": [Path(path).relative_to(data.folder).as_posix() for path in data.paths],
            "base": str(Path(base).resolve())}


@dataclass
class Start:
    """What --in names: a base model for a new run, or the training state (resume) of a run to continue."""
    path: Path
    base: Path
    mask: Mask
    settings: TrainSettings
    resume: dict | None = None

    @classmethod
    def open(cls, path, options, mask_name):
        path = Path(path)
        resume = read_training_state(path)
        return cls.continued(path, resume, options, mask_name) if resume else cls.new(path, options, mask_name)

    @classmethod
    def new(cls, path, options, mask_name):
        mask = load_mask(mask_name or DEFAULT_MASK)
        settings = with_options(TrainSettings(height=mask.size[0], width=mask.size[1]), options)
        return cls(path, path, mask, settings)

    @classmethod
    def continued(cls, path, resume, options, mask_name):
        """The run of a training state with its settings and mask; of the options only device is used."""
        identity = resume["identity"]
        mask = stored_mask(identity.get("mask"))
        settings = settings_from_dict(identity["settings"])
        if options.get("device"):
            settings = replace(settings, device=options["device"])
        stored = flat(settings)
        ignored = [f"{key.replace('_', '-')} {value} (the run's: {stored[key]})" for key, value in options.items()
                   if key != "device" and stored.get(key) != value]
        if mask_name and mask_name != mask.name:
            ignored.insert(0, f"mask {mask_name} (the run's: {mask.name})")
        print(f"Continuing the run saved in {path}, with its settings and mask")
        if ignored:
            print(f"Ignored options: {', '.join(ignored)}")
        return cls(path, Path(identity["base"]), mask, settings, resume)

    def check_data(self, data):
        if not self.resume:
            return
        identity = self.resume["identity"]
        current = run_identity(self.settings, self.mask, data, self.base)
        changed = [key for key in ("labels", "images") if identity[key] != current[key]]
        if changed:
            raise ValueError(f"{self.path} belongs to a run with other {' and '.join(changed)}: give the same "
                             "--labels and --training-data as that run, or start a new run with --in and a base model")


def learn(labels_file, training_dir, start, options=None, mask_name=None, test_dir=None, skip_no_data=False,
          out_dir=None, metrics_file="metrics.json", report_file="report.md"):
    """Trains a classifier. start is a base model file or the checkpoint.pt of a run to continue; options are
    TrainSettings and Effects fields by name, used for new runs."""
    start = Start.open(start, options or {}, mask_name)
    settings, mask = start.settings, start.mask
    data = training_images(labels_file, training_dir, skip_no_data, mask.split)
    start.check_data(data)
    warn_unlisted(data, training_dir)
    test_data = labelled_images(data.labels, test_dir, mask.split) if test_dir else None
    if test_data:
        warn_unlisted(test_data, test_dir)
        if not test_data.paths:
            raise ValueError(f"no images for any label in {test_dir}")
    device = pick_device(settings.device)
    size = settings.height, settings.width
    augmenter = ImageAugmenter(image_tensors(data.paths, *size, mask), settings.effects, device)
    sampler = ClassSampler(data.classes, len(data.labels), device)
    test = (image_tensors(test_data.paths, *size, mask), torch.tensor(test_data.classes)) if test_data else None

    if not out_dir:
        out_dir = start.path.parent if start.resume else get_next_numbered_dir(MODELS_DIR, "classifier_")
    out_dir = Path(out_dir)
    checkpoint = Checkpoint(out_dir, run_identity(settings, mask, data, start.base))
    print(f"Writing to {out_dir} with mask {mask.name}; if the run stops, continue it with --in {checkpoint.path}")
    model, training = train(augmenter, sampler, test, settings, start.base, device, checkpoint, start.resume)

    paths, parity = export_model(model, augmenter, sampler, data.labels, settings, mask, out_dir)
    print(f"Export check on {parity['images']} training images with effects: fp32 ONNX vs PyTorch max logit "
          f"difference {parity['fp32_max_logit_difference']:.2e}, int8 vs fp32 top-1 agreement "
          f"{parity['int8_top1_agreement']:.1%}")
    if parity["int8_top1_agreement"] < MIN_INT8_AGREEMENT:
        print(f"WARNING: the int8 model agrees with the fp32 model on only "
              f"{parity['int8_top1_agreement']:.1%} of the images (below {MIN_INT8_AGREEMENT:.0%})")
    files = measure_files(paths, *size)
    sources = {"labels": str(labels_file), "training_data": str(training_dir),
               "test_data": str(test_dir) if test_dir else None, "base": str(start.base), "mask": mask.name}
    out_dir.joinpath(metrics_file).write_text(json.dumps(
        {"data": sources, "training": training, "files": files, "export_check": parity}, indent=1), encoding="utf-8")
    out_dir.joinpath(report_file).write_text(report(data, test_data, sources, training, files, parity, mask, out_dir),
                                             encoding="utf-8")
    checkpoint.remove()
    return out_dir, files


def share_text(count, total):
    return f"{count}/{total} ({count / total:.1%})" if total else "-"


def score_text(scores, key):
    return f"{scores[key]:.3f}" if scores else ""


def crop_text(mask):
    if mask.whole_frame:
        return "the whole camera frame"
    return f"the {mask.shape} overlay's bounding box plus {mask.margin:.0%} margin on each side"


def report(data, test_data, sources, training, files, parity, mask, out_dir):
    settings = training["settings"]
    effects = settings["effects"]
    cropped = sum(is_cropped(path) for path in data.paths)
    lines = [
        f"# Classifier {out_dir.name}",
        "",
        f"Labels: `{sources['labels']}`, {len(data.labels)} classes. Training data: `{sources['training_data']}`, "
        f"{len(data.paths)} images ({cropped} tagged cropped and used as they are, the others cropped to "
        f"{crop_text(mask)}).",
        f"Mask: `{mask.name}`{f' ({mask.description})' if mask.description else ''}.",
    ]
    if data.empty:
        lines.append(f"Left out because they have no images: {len(data.empty)} ({', '.join(data.empty)}).")
    if data.unlisted:
        lines.append(f"Ignored folders without a label: {', '.join(data.unlisted)}.")
    lines += [
        f"Test data: `{sources['test_data']}`, {len(test_data.paths)} images." if test_data else "Test data: none.",
        "",
        "## Settings",
        "",
        f"Input {settings['height']}x{settings['width']} (H x W), RGB in [0, 1], ImageNet normalization inside "
        f"the model. Base: `{sources['base']}` (EfficientNet-Lite0 and embedding neck), cosine softmax head "
        "initialized with the mean embedding of each class's images without effects.",
        f"Stage 1 (neck and head): {settings['head_epochs']} epochs, lr {settings['head_lr']}. "
        f"Stage 2 (backbone stages {settings['tune_from_stage']}+ as well): {settings['tune_epochs']} epochs, "
        f"lr {settings['backbone_lr']}. {training['steps_per_epoch']} steps of {settings['batch']} images per epoch "
        f"(each image about {settings['views']} times), label smoothing {settings['label_smoothing']}, "
        f"seed {settings['seed']}.",
        "Effects (0 is off): " + ", ".join(f"{name.replace('_', '-')} {value}" for name, value in effects.items())
        + ".",
        f"Device: {training['device']}, training time {training['minutes']:.1f} min.",
        "",
        "| Stage | Epoch | Loss | Train top-1 | Test top-1 | Test top-5 |",
        "|---|---|---|---|---|---|",
    ]
    for row in training["history"]:
        loss = f"{row['loss']:.3f}" if "loss" in row else ""
        train_top1 = f"{row['train_top1']:.3f}" if "train_top1" in row else ""
        lines.append(f"| {row['stage']} | {row['epoch']} | {loss} | {train_top1} | {score_text(row['test'], 'top1')} | "
                     f"{score_text(row['test'], 'top5')} |")
    if training["test_per_class"]:
        lines += ["", "## Test results per label", "", "| Label | Images | Top-1 | Top-5 |", "|---|---|---|---|"]
        for label, result in zip(data.labels, training["test_per_class"]):
            images = result["images"]
            lines.append(f"| {label} | {images} | {share_text(result['top1'], images)} | "
                         f"{share_text(result['top5'], images)} |"
                         if images else f"| {label} | 0 | - | - |")
    lines += [
        "",
        "## Files",
        "",
        "| File | Size (MB) | CPU latency, 1 thread (ms) |",
        "|---|---|---|",
        *[f"| {label} | {file['size_mb']:.1f} | {file['latency_ms']:.1f} |" for label, file in files.items()],
        "",
        f"Export check on {parity['images']} training images with effects (a check of the export, not an accuracy "
        "evaluation; they are the calibration images of the int8 quantization, so the agreement is optimistic): "
        f"maximum logit difference between the fp32 ONNX file and the PyTorch model "
        f"{parity['fp32_max_logit_difference']:.2e}; the int8 file gives the same top-1 class as the fp32 file on "
        f"{parity['int8_top1_agreement']:.1%} of the images.",
        "",
        "## Using the model",
        "",
        f"Files: `model.onnx` (int8) and `model_fp32.onnx` (float reference), ONNX opset 17, `classes.json` with the "
        "label of each class.",
        "",
        "Input:",
        "",
        f"- name `image`, float32 tensor of shape 1 x 3 x {settings['height']} x {settings['width']} (N x C x H x W; "
        "the batch dimension is dynamic)",
        "- RGB channel order, values in [0, 1] (pixel / 255); the ImageNet normalization is inside the model",
        f"- content: {crop_text(mask)} (mask `{mask.name}`, stored in `classes.json`), center-cropped to the "
        "aspect ratio of the input and downscaled with antialiasing (PIL `BILINEAR`, as `entify identify` does)",
        "",
        "Output: name `logits`, shape 1 x classes, one logit per class in the order of `classes.json`.",
    ]
    return "\n".join(lines) + "\n"
