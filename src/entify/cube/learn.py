import json
from collections import Counter
from pathlib import Path

from entify.cube.export import FP32_FILE, INT8_FILE, export_model, measure_files, next_model_dir
from entify.cube.paths import MODEL_DIR, POOL_FILE
from entify.cube.settings import TrainSettings
from entify.cube.train import load_cards, train


MIN_INT8_AGREEMENT = 0.98


def learn(settings=None, pool_file=POOL_FILE, out_dir=None):
    settings = settings or TrainSettings()
    cards = load_cards(pool_file)
    model, training = train(cards, settings)
    out_dir = Path(out_dir) if out_dir else next_model_dir(MODEL_DIR)
    paths, parity = export_model(model, cards, settings, out_dir)
    print(f"Export check on {parity['images']} rendered views: fp32 ONNX vs PyTorch max logit difference "
          f"{parity['fp32_max_logit_difference']:.2e}, int8 vs fp32 top-1 agreement "
          f"{parity['int8_top1_agreement']:.1%}")
    if parity["int8_top1_agreement"] < MIN_INT8_AGREEMENT:
        print(f"WARNING: the int8 model agrees with the fp32 model on only "
              f"{parity['int8_top1_agreement']:.1%} of the views (below {MIN_INT8_AGREEMENT:.0%})")
    files = measure_files(paths, settings.height, settings.width)
    (out_dir / "metrics.json").write_text(
        json.dumps({"training": training, "files": files, "export_check": parity}, indent=1), encoding="utf-8")
    (out_dir / "report.md").write_text(report(cards, training, files, parity, out_dir), encoding="utf-8")
    return out_dir, files


def report(cards, training, files, parity, out_dir):
    settings = training["settings"]
    entries = list(cards.manifest.values())
    languages = Counter(entry["lang"] for entry in entries)
    statuses = Counter(entry["image_status"] for entry in entries)
    lines = [
        f"# Cube classifier {out_dir.name}",
        "",
        f"Pool: `{cards.pool['source']}`, {cards.classes} classes, {len(cards.image_paths)} reference images "
        f"(double-faced cards contribute both faces to their class)."
        + (f" Skipped because their image is missing: {len(cards.skipped)} ({', '.join(cards.skipped)})."
           if cards.skipped else ""),
        f"Images: {languages.get('de', 0)} German, {languages.get('en', 0)} English fallback "
        f"({', '.join(f'{status}: {count}' for status, count in sorted(statuses.items()))}).",
        "",
        "## Settings",
        "",
        f"Input {settings['height']}x{settings['width']} (H x W), RGB in [0, 1], ImageNet normalization inside "
        "the model. Base: EfficientNet-Lite0 with the embedding neck of dhvazquez/mtg_card_identification_embeddings "
        "(MIT), cosine softmax head initialized with the class prototypes of the clean reference images.",
        f"Stage 1 (neck and head): {settings['head_epochs']} epochs, lr {settings['head_lr']}. "
        f"Stage 2 (backbone stages {settings['tune_from_stage']}+ as well): {settings['tune_epochs']} epochs, "
        f"lr {settings['backbone_lr']}. {settings['steps']} steps of {settings['batch']} rendered views per epoch, "
        f"label smoothing {settings['label_smoothing']}, seed {settings['seed']}.",
        f"Device: {training['device']}, training time {training['minutes']:.1f} min.",
        "",
        "| Stage | Epoch | Loss | Train top-1 | Validation top-1 |",
        "|---|---|---|---|---|",
    ]
    for row in training["history"]:
        loss = f"{row['loss']:.3f}" if "loss" in row else ""
        train_top1 = f"{row['train_top1']:.3f}" if "train_top1" in row else ""
        lines.append(f"| {row['stage']} | {row['epoch']} | {loss} | {train_top1} | {row['val_top1']:.3f} |")
    lines += [
        "",
        "Validation: 2 rendered views per class with the training augmentation (other random draws). Accuracy on "
        "real photos is measured separately with benchmarks/compare_card_scan.py.",
        "",
        "| File | Size (MB) | CPU latency, 1 thread (ms) |",
        "|---|---|---|",
    ]
    lines += [f"| {label} | {file['size_mb']:.1f} | {file['latency_ms']:.1f} |" for label, file in files.items()]
    lines += [
        "",
        f"Export check on {parity['images']} rendered calibration views (a check of the export, not an accuracy "
        f"evaluation; the views are the calibration views of the int8 quantization, so the agreement is "
        f"optimistic): maximum logit difference between the fp32 ONNX file and the PyTorch model "
        f"{parity['fp32_max_logit_difference']:.2e}; the int8 file gives the same top-1 class as the fp32 file on "
        f"{parity['int8_top1_agreement']:.1%} of the views.",
    ]
    lines += [
        "",
        "## Using the model",
        "",
        f"Files: `{INT8_FILE}` (int8, for the app) and `{FP32_FILE}` (float reference), ONNX opset 17.",
        "",
        "Input:",
        "",
        "- name `image`, float32 tensor of shape 1 x 3 x "
        f"{settings['height']} x {settings['width']} (N x C x H x W; the batch dimension is dynamic)",
        "- RGB channel order, values in [0, 1] (pixel / 255); the ImageNet normalization (mean 0.485, 0.456, 0.406, "
        "std 0.229, 0.224, 0.225) is inside the model, so do not normalize before",
        "- content: the app's card-shaped guide box plus its 10% margin on each side (card aspect 63:88, the card "
        "roughly filling the guide), cropped to the aspect ratio of the input without padding or stretching",
        "- resize: downscale the crop with antialiasing, e.g. PIL's `BILINEAR` resize (used by `entify identify`) "
        "or PyTorch `interpolate(mode=\"bilinear\", antialias=True, align_corners=False)`, which agree to about "
        "1/255. Training views are rendered directly at the input size from reference images scaled down with "
        "Lanczos, so they contain no aliasing; a resize without antialiasing (nearest, or plain bilinear sampling "
        "of a much larger frame) gives a different, aliased input",
        "",
        "Output: name `logits`, shape 1 x classes, one logit per class in the order of `classes.json` "
        "(`class_index`). To consider only the cards in the current cube, set the logits of all other classes to "
        "-inf (or drop them) before the softmax. Setting them to 0 is wrong: a logit of 0 is still a valid score "
        "and would keep inactive cards in the ranking.",
    ]
    return "\n".join(lines) + "\n"
