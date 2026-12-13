import argparse
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from entify import __version__
from entify.classify.collect import DEFAULT_OUT as DEFAULT_PHOTOS_OUT, run_collect
from entify.classify.mask import DEFAULT_MASK, builtin_masks, parse_size
from entify.classify.paths import MODEL_PREFIX
from entify.classify.settings import Effects, TrainSettings
from entify.images import find_images, load_image, save_image
from entify.models import DEFAULT_MODEL, ModelError, load_model
from entify.storage import PROJECT_ROOT

DEFAULT_CSV = Path("outputs/results.csv")
DEFAULT_OUT = Path("outputs")
DEFAULT_DATASET = Path("data/coco_subset")
DEFAULT_COMPARISON_OUT = Path("outputs/comparison")
DEFAULT_CHECK_DIR = Path("checks")
DEFAULT_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
ALL_SORTS = "*"


def fraction(text):
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"{text} is not between 0 and 1")
    return value


def progress(items):
    # One bar over all images, hidden for a single image and when the output is not a terminal.
    return tqdm(items, desc="images", unit="img", disable=None if len(items) > 1 else True)


def open_model(args, confidence):
    print(f"Loading model {args.model}")
    try:
        model = load_model(args.model, args.labels, confidence, args.overlap, args.min_area, args.verbose)
    except (ModelError, ValueError) as error:
        raise SystemExit(f"entify: {error}")
    if args.tile and model.kind != "boxes":
        # Segmentation models lose the surrounding context in small tiles and then mislabel whole regions.
        raise SystemExit("entify: --tile only works with box models, not with segmentation models")
    return model


def check_categories(model, names):
    valid = model.selectable_categories
    unknown = [name for name in names if name not in valid]
    if unknown:
        raise SystemExit(
            f"entify: argument -s/--sort: invalid choice: {', '.join(map(repr, unknown))} for model {model.name} "
            f"(choose from {ALL_SORTS}, {', '.join(sorted(valid))})"
        )


def image_paths(args):
    paths = find_images(args.path)
    if not paths:
        raise SystemExit(f"entify: no images found in {args.path}")
    return paths


def find_objects(model, image, args):
    from entify.sharpening import sharpen
    from entify.tiling import detect_tiled

    if args.sharpen:
        image = sharpen(image, args.sharpen)
    return detect_tiled(model, image, args.overlap) if args.tile else model.detect(image)


def counts_by_threshold(detections, thresholds):
    # The model runs once at the lowest threshold; higher thresholds only filter the stored scores.
    return ", ".join(f"{int((detections.scores >= threshold).sum())} at {threshold:.2f}" for threshold in thresholds)


def predict_dataset(model, dataset, files, args, thresholds):
    predictions = {}
    for n, name in enumerate(progress(files), 1):
        predictions[name] = find_objects(model, load_image(dataset / "images" / name), args)
        tqdm.write(f"[{n}/{len(files)}] {name}: {counts_by_threshold(predictions[name], thresholds)}")
    return predictions


def process_images(args, model, paths, handle_image):
    from entify.counting import count_by_category

    results = {}
    for n, path in enumerate(progress(paths), 1):
        image = load_image(path)
        results[path.name] = find_objects(model, image, args)
        tqdm.write(f"[{n}/{len(paths)}] {path.name}: {handle_image(path, image, results[path.name])}")
    return count_by_category(results, model.categories)


def save_csv(counts, path):
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        counts.to_csv(path, index=False)
        print(f"\nCounts written to {path}")


def count(args):
    from entify.counting import totals

    paths = image_paths(args)
    model = open_model(args, args.confidence)
    counts = process_images(args, model, paths, lambda path, image, detections: f"{len(detections.labels)} objects")
    print()
    print(totals(counts).to_string() if not counts.empty else "No objects detected.")
    save_csv(counts, args.csv)


def mark(args):
    from entify.marking import render

    paths = image_paths(args)
    model = open_model(args, args.confidence)
    all_sorts = ALL_SORTS in args.sort
    sorts = list(model.selectable_categories) if all_sorts else list(dict.fromkeys(args.sort))
    check_categories(model, sorts)
    model.select(None if all_sorts else sorts)
    suffix = "all" if all_sorts else "_".join(sort.replace(" ", "_") for sort in sorts)

    def save_marked(path, image, detections):
        groups = [(sort, detections.only(model.categories.index(sort))) for sort in sorts]
        if all_sorts:
            groups = [(sort, selected) for sort, selected in groups if len(selected.labels)]
        target = args.out / f"{path.stem}_{suffix}.jpg"
        save_image(render(image, groups, args.print_confidence, args.dim), target)
        found = ", ".join(f"{len(selected.labels)} {sort}" for sort, selected in groups) or "nothing found"
        return f"{found} -> {target}"

    counts = process_images(args, model, paths, save_marked)
    save_csv(counts, args.csv)


def compare(args):
    from entify import comparison

    truth, files = comparison.load_ground_truth(args.path / "annotations.json")
    thresholds = sorted(set(args.thresholds))
    model = open_model(args, thresholds[0])
    predictions = predict_dataset(model, args.path, files, args, thresholds)

    summary, by_category, true, predicted = comparison.compare(truth, predictions, thresholds, model.categories)
    best = comparison.best_threshold(summary)
    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "summary.csv", index=False)
    by_category.to_csv(args.out / "errors_by_category.csv", index=False)
    comparison.plot_error_by_threshold(summary, args.out / "error_by_threshold.png")
    comparison.plot_predicted_vs_true(true, predicted[best], best, args.out / "predicted_vs_true.png")

    print()
    print(comparison.summary_table(summary).to_string(index=False))
    print(f"\nLowest counting error at threshold {best:.2f}. Largest errors there:")
    print(comparison.worst_categories(by_category, best).to_string(index=False))
    print(f"\nResults written to {args.out}")


def check(args):
    try:
        from entify.check.server import run_check
    except ImportError:
        raise SystemExit('entify: the check app needs extra packages: pip install -e ".[check]"')
    paths = image_paths(args)
    model = open_model(args, args.confidence)
    scope = None if not args.sort or ALL_SORTS in args.sort else list(dict.fromkeys(args.sort))
    if scope:
        check_categories(model, scope)
    out = args.out or DEFAULT_CHECK_DIR / (args.path.stem if args.path.is_file() else args.path.resolve().name)
    run_check(paths, model, lambda model, image: find_objects(model, image, args), out, args.port,
              not args.no_browser, args.verbose, scope)


def count_accuracy(model, samples, args):
    from entify import comparison
    from entify.training import ground_truth_pairs

    predictions = {}
    for sample in progress(samples):
        detections = find_objects(model, load_image(sample.path), args)
        # On images checked only for some categories, only those are counted (the others are not ground truth).
        if sample.checked is not None:
            detections = detections.where(np.isin(detections.labels,
                                                  [model.categories.index(name) for name in sample.checked]))
        predictions[sample.path.name] = detections
    summary, *_ = comparison.compare(ground_truth_pairs(samples), predictions, [args.confidence], model.categories)
    row = summary.iloc[0]
    return {
        "images": len(samples), "true": int(row["true objects"]), "predicted": int(row["predicted objects"]),
        "mae": float(row["mean absolute error per image"]),
    }


def tune(args):
    from entify import training

    checked = training.checked_samples(args.path)
    if not checked:
        raise SystemExit(f"entify: no image in {args.path} is ticked as checked (the checkbox in entify check)")
    model = open_model(args, args.confidence)
    if model.kind != "boxes":
        raise SystemExit("entify: fine-tuning is only supported for object detectors")

    checked_train, checked_held_out = training.split(checked, args.val_split, args.seed)
    coco_train, coco_check = [], []
    if args.mix_coco or args.check_coco:
        if not training.uses_coco_categories(model):
            print("COCO images are not mixed in: the model does not use the COCO categories")
        elif not (args.coco / "annotations.json").exists():
            print(f"COCO images are not mixed in: {args.coco} not found (python scripts/fetch_coco_subset.py)")
        else:
            wanted = args.mix_coco + args.check_coco
            coco = training.coco_samples(args.coco, wanted, args.seed, {sample.path.name for sample in checked})
            mix = args.mix_coco
            if len(coco) < wanted:
                # The checked images are left out, so a small dataset may not have enough left: split what there is.
                mix = round(len(coco) * args.mix_coco / wanted)
                print(f"Only {len(coco)} COCO images in {args.coco} besides the checked ones: "
                      f"{mix} mixed in, {len(coco) - mix} for the before/after check")
            coco_train, coco_check = coco[:mix], coco[mix:]
    train = checked_train + coco_train
    print(f"Training on {len(checked_train)} checked ({training.describe_checked(checked_train)}) and "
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
    before = {name: count_accuracy(model, samples, args) for name, samples in checks}

    print(f"\nFine-tuning for {args.epochs} epochs")
    started = time.perf_counter()
    losses = training.tune(model, train, args.epochs, args.lr, not args.unfreeze_all, args.seed)
    minutes = (time.perf_counter() - started) / 60

    out = args.out or training.next_model_dir(model.name)
    training.save_tuned(model, out, {
        "base_model": model.name,
        "training": {
            "check": str(args.path), "checked_images": len(checked_train), "coco_images": len(coco_train),
            "checked_scope": training.describe_checked(checked_train),
            "epochs": args.epochs, "learning_rate": args.lr, "backbone_frozen": not args.unfreeze_all,
            "seed": args.seed, "loss_per_epoch": losses,
            # Every image the model saw in training or the check, so benchmarks can leave them out.
            "images": {
                "train": [str(sample.path.resolve()) for sample in train],
                "check": [str(sample.path.resolve()) for sample in checked_held_out + coco_check],
            },
        },
    })
    print(f"\nSaved to {out}. Counting accuracy after fine-tuning (model loaded from there)")
    tuned = load_model(out, args.labels, args.confidence, args.overlap, args.min_area, args.verbose)
    after = {name: count_accuracy(tuned, samples, args) for name, samples in checks}

    report = tune_report(model.name, out, args, before, after, losses, minutes, training.describe_checked(checked))
    (Path(out) / "tune_report.md").write_text(report, encoding="utf-8")
    print("\n" + report)


def tune_report(base, out, args, before, after, losses, minutes, checked):
    lines = [
        f"# Fine-tuning {Path(base).name}",
        "",
        f"New model: `{out}`. Use it with `-m {out}`.",
        "",
        f"Epochs: {args.epochs}, learning rate: {args.lr}, backbone {'trained' if args.unfreeze_all else 'frozen'}, "
        f"seed: {args.seed}, training time: {minutes:.1f} min.",
        f"Loss per epoch: {', '.join(f'{loss:.3f}' for loss in losses)}.",
        f"Checked images: {checked}.",
        "",
        f"Counting accuracy at confidence {args.confidence}:",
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


LEARN_OPTIONS = ("batch", "views", "head_epochs", "tune_epochs", "head_lr", "backbone_lr", "seed", "device")
EFFECT_OPTIONS = ("flip", "rotate", "shift", "scale", "perspective", "brightness", "contrast", "warmth", "blur",
                  "noise", "jpeg_compress")
CLASSIFY_EXTRA = 'pip install -e ".[classify]"'


def learn(args):
    try:
        from entify.classify.learn import learn as learn_model
    except ModuleNotFoundError as error:
        raise SystemExit(f"entify: {error}. Learning needs extra packages: {CLASSIFY_EXTRA} "
                         "(for AMD GPUs on Windows see scripts/install_rocm_torch.ps1)")
    if not args.start.is_file():
        raise SystemExit(f"entify: {args.start} not found")
    # Only the options given: a continued run keeps the settings it was started with.
    options = {name: getattr(args, name) for name in LEARN_OPTIONS + EFFECT_OPTIONS if getattr(args, name) is not None}
    if args.size:
        options["height"], options["width"] = args.size
    try:
        out, files = learn_model(args.labels, args.training_data, args.start, options, args.mask, args.test_data,
                                 args.skip_no_data, args.out)
    except (OSError, ValueError) as error:
        raise SystemExit(f"entify: {error}")
    print(f"\nModel written to {out}, report in {out / 'report.md'}")
    for label, file in files.items():
        print(f"  {label}: {file['size_mb']:.1f} MB, {file['latency_ms']:.1f} ms per image on one CPU thread")


def identify(args):
    try:
        from entify.classify.identify import Identifier, IdentifyError, latest_model
    except ModuleNotFoundError as error:
        raise SystemExit(f"entify: {error}. Identifying images needs extra packages: {CLASSIFY_EXTRA}")

    try:
        identifier = Identifier(args.model or latest_model(), int8=not args.fp32)
    except IdentifyError as error:
        raise SystemExit(f"entify: {error}")
    print(f"Model {identifier.model_dir}, mask {identifier.mask.name}")
    for path in image_paths(args):
        print(f"\n{path.name}:")
        for rank, (probability, class_index) in enumerate(identifier.identify_file(path, args.top), 1):
            print(f"  {rank}. {probability:6.1%}  {identifier.labels[class_index]}")


def check_certificate(args):
    if bool(args.cert) != bool(args.key):
        raise SystemExit("entify: --cert and --key go together")


def collect(args):
    check_certificate(args)
    run_collect(args.host, args.port, args.out, args.labels, args.tags, args.num_samples, args.mask, args.model,
                args.detect_confidence, args.cert, args.key)


def test(args):
    check_certificate(args)
    try:
        from entify.classify.tester import run_test
    except ModuleNotFoundError as error:
        raise SystemExit(f"entify: {error}. Testing needs extra packages: {CLASSIFY_EXTRA}")
    run_test(args.model, args.labels, args.fp32, args.host, args.port, args.cert, args.key)


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not at least 1")
    return value


def non_negative(text):
    value = float(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text} is negative")
    return value


def jpeg_quality(text):
    value = int(text)
    if not 0 <= value <= 100:
        raise argparse.ArgumentTypeError(f"{text} is not between 0 and 100")
    return value


def add_serve_options(parser):
    parser.add_argument(
        "--host", default="127.0.0.1",
        help="address to serve on, the PC's LAN address to reach it from a phone (default: 127.0.0.1)",
    )
    parser.add_argument("--port", type=int, default=1616, help="port to serve on (default: 1616)")
    parser.add_argument(
        "--cert", type=Path, help="TLS certificate (PEM) to serve with instead of a self-signed one, needs --key",
    )
    parser.add_argument("--key", type=Path, help="private key (PEM) of --cert")


def shown(path):
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path


def input_size(text):
    try:
        return parse_size(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error))


def mask_help(command):
    return (f"kind of object: the guide over the camera and the crop the model gets, {command}; one of "
            f"{', '.join(builtin_masks())} or the path of a mask file (default: {DEFAULT_MASK})")


def add_model_options(parser, model=True):
    # model=False leaves out -m, for scripts that take several models.
    if model:
        parser.add_argument(
            "-m", "--model", "--preset", dest="model", default=DEFAULT_MODEL, metavar="MODEL",
            help=f"KerasHub preset, model folder, .keras file or SavedModel (default: {DEFAULT_MODEL})",
        )
    parser.add_argument(
        "--labels", type=Path, metavar="FILE",
        help="category names of the model, one per line or a JSON list (needed for models Entify does not know)",
    )
    parser.add_argument(
        "-o", "--overlap", type=fraction, default=0.5,
        help="maximum overlap (IoU) between two detections before the weaker one is removed, 1 keeps all (default: 0.5)",
    )
    parser.add_argument(
        "--min-area", type=int, metavar="PIXELS",
        help="segmentation models: smallest region in pixels that counts as an object (default: 0.05%% of the image area)",
    )
    parser.add_argument(
        "-t", "--tile", action="store_true",
        help="detect in overlapping 640 px tiles to find small objects in large images",
    )
    parser.add_argument(
        "--sharpen", type=float, nargs="?", const=1.0, metavar="AMOUNT",
        help="sharpen images before detection with an unsharp mask (default amount: 1.0)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="show TensorFlow and KerasHub log messages")


def build_parser():
    parser = argparse.ArgumentParser(prog="entify", description="Count and mark objects in images.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    model_options = argparse.ArgumentParser(add_help=False)
    add_model_options(model_options)

    input_options = argparse.ArgumentParser(add_help=False)
    input_options.add_argument("path", type=Path, help="image file or folder of images")
    input_options.add_argument(
        "-c", "--confidence", type=fraction, default=0.5,
        help="minimum confidence score of a detection (default: 0.5)",
    )

    csv_options = argparse.ArgumentParser(add_help=False)
    csv_options.add_argument(
        "--csv", type=Path, nargs="?", const=DEFAULT_CSV, metavar="FILE",
        help=f"write counts per image and category to a CSV file (default file: {DEFAULT_CSV})",
    )

    count_parser = commands.add_parser(
        "count", parents=[input_options, csv_options, model_options],
        help="detect and count objects in an image or a folder of images",
    )
    count_parser.set_defaults(handler=count)

    mark_parser = commands.add_parser(
        "mark", parents=[input_options, csv_options, model_options],
        help="mark all objects of the chosen categories",
    )
    mark_parser.add_argument(
        "-s", "--sort", required=True, action="extend", nargs="+", metavar="CATEGORY",
        help="one or more categories of the model to mark, e.g. -s bird car or -s bird -s car, * selects all",
    )
    mark_parser.add_argument(
        "--print-confidence", action="store_true", help="print the confidence score next to each object"
    )
    mark_parser.add_argument("--dim", action="store_true", help="darken everything outside the objects")
    mark_parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT,
        help=f"folder for the marked images (default: {DEFAULT_OUT})",
    )
    mark_parser.set_defaults(handler=mark)

    compare_parser = commands.add_parser(
        "compare", parents=[model_options], help="compare predicted counts with ground truth in COCO format"
    )
    compare_parser.add_argument(
        "path", type=Path, nargs="?", default=DEFAULT_DATASET,
        help=f"folder with images/ and annotations.json (default: {DEFAULT_DATASET})",
    )
    compare_parser.add_argument(
        "--thresholds", type=fraction, nargs="+", default=DEFAULT_THRESHOLDS, metavar="VALUE",
        help=f"confidence thresholds to compare (default: {' '.join(map(str, DEFAULT_THRESHOLDS))})",
    )
    compare_parser.add_argument(
        "--out", type=Path, default=DEFAULT_COMPARISON_OUT,
        help=f"folder for tables and plots (default: {DEFAULT_COMPARISON_OUT})",
    )
    compare_parser.set_defaults(handler=compare)

    check_parser = commands.add_parser(
        "check", parents=[input_options, model_options],
        help="check and correct the detections in a browser, saved as COCO annotations",
    )
    check_parser.add_argument(
        "-s", "--sort", action="extend", nargs="+", metavar="CATEGORY",
        help="only check these categories, e.g. -s person: the checkbox then means all objects of these categories "
             "are checked, and only they are shown at first (default: all categories)",
    )
    check_parser.add_argument(
        "--out", type=Path, metavar="FOLDER",
        help=f"folder for annotations.json (default: {DEFAULT_CHECK_DIR}/<name of PATH>)",
    )
    check_parser.add_argument("--port", type=int, default=8123, help="local port of the web app (default: 8123)")
    check_parser.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    check_parser.set_defaults(handler=check)

    tune_parser = commands.add_parser(
        "tune", parents=[model_options],
        help="fine-tune an object detector on the corrections from entify check",
    )
    tune_parser.add_argument("path", type=Path, help="check folder with annotations.json")
    tune_parser.add_argument(
        "-c", "--confidence", type=fraction, default=0.5,
        help="confidence used for the before/after counting check (default: 0.5)",
    )
    tune_parser.add_argument("--epochs", type=int, default=5, help="passes over the training images (default: 5)")
    tune_parser.add_argument("--lr", type=float, default=1e-5, help="learning rate (default: 1e-5)")
    tune_parser.add_argument(
        "--mix-coco", type=int, default=50, metavar="COUNT",
        help="COCO images mixed into training so the model keeps its other categories (default: 50)",
    )
    tune_parser.add_argument(
        "--check-coco", type=int, default=20, metavar="COUNT",
        help="further COCO images for the before/after check (default: 20)",
    )
    tune_parser.add_argument(
        "--coco", type=Path, default=DEFAULT_DATASET,
        help=f"COCO-format dataset to take those images from (default: {DEFAULT_DATASET})",
    )
    tune_parser.add_argument(
        "--val-split", type=fraction, default=0.2,
        help="share of checked images held out for the before/after check (default: 0.2)",
    )
    tune_parser.add_argument("--seed", type=int, default=0, help="seed for splitting and shuffling (default: 0)")
    tune_parser.add_argument(
        "--unfreeze-all", action="store_true", help="also train the pretrained backbone (slower, needs more data)",
    )
    tune_parser.add_argument(
        "--out", type=Path, metavar="FOLDER",
        help="folder for the new model (default: models/<model>_ft<N>)",
    )
    tune_parser.set_defaults(handler=tune)

    defaults = TrainSettings()
    learn_parser = commands.add_parser(
        "learn", help="train an image classifier from labelled images, one folder per label",
    )
    learn_parser.add_argument(
        "--labels", type=Path, required=True, metavar="CSV",
        help="CSV with one label per row (first column); every label is a class, in this order",
    )
    learn_parser.add_argument(
        "--training-data", type=Path, required=True, metavar="FOLDER",
        help="folder with one subfolder of images per label, named as entify collect names them; images tagged "
             "cropped (name_cropped.jpg) are used as they are, all others are cropped with the mask",
    )
    learn_parser.add_argument(
        "--in", dest="start", type=Path, required=True, metavar="FILE",
        help="base model to start a new run from (EfficientNet-Lite0, such as models/base/dhvazquez_mtg/best.pt), "
             "or the checkpoint.pt of a stopped run to continue it with its settings",
    )
    learn_parser.add_argument("--mask", help=mask_help("for a new run"))
    learn_parser.add_argument(
        "--test-data", type=Path, metavar="FOLDER",
        help="test images laid out like --training-data and kept apart from them; accuracy on them is measured "
             "after every epoch",
    )
    learn_parser.add_argument(
        "--skip-no-data", action="store_true", help="leave out labels without images instead of stopping",
    )
    learn_parser.add_argument(
        "--size", type=input_size, metavar="HxW", help="model input size, multiples of 32 (default: the mask's)",
    )
    learn_parser.add_argument(
        "--batch", type=positive, help=f"batch size (default: {defaults.batch})",
    )
    learn_parser.add_argument(
        "--views", type=positive,
        help="how often each training image is used per epoch on average, each time with other effects; sets the "
             f"steps per epoch (default: {defaults.views})",
    )
    learn_parser.add_argument(
        "--head-epochs", type=int,
        help=f"epochs that train only the embedding neck and class head (default: {defaults.head_epochs})",
    )
    learn_parser.add_argument(
        "--tune-epochs", type=int,
        help=f"epochs that also train the upper backbone (default: {defaults.tune_epochs})",
    )
    learn_parser.add_argument(
        "--head-lr", type=float,
        help=f"learning rate of the head (default: {defaults.head_lr})",
    )
    learn_parser.add_argument(
        "--backbone-lr", type=float,
        help=f"learning rate while fine-tuning the backbone (default: {defaults.backbone_lr})",
    )
    learn_parser.add_argument(
        "--seed", type=int, help=f"training seed (default: {defaults.seed})",
    )
    learn_parser.add_argument("--device", help="torch device, e.g. cuda or cpu (default: the GPU if available)")
    learn_parser.add_argument(
        "--out", type=Path, metavar="FOLDER",
        help=f"folder for the model (default: models/{MODEL_PREFIX}<N>, or the folder of a continued run); the "
             "training state is saved there as checkpoint.pt after every epoch",
    )
    effects = defaults.effects
    effect_options = learn_parser.add_argument_group(
        "effects", "random changes to the training images, each drawn anew for every use; 0 turns an effect off",
    )
    effect_options.add_argument(
        "--flip", action="store_true", default=None,
        help="mirror half of the images left to right (off by default: wrong for text and cards)",
    )
    effect_options.add_argument(
        "--rotate", type=non_negative, metavar="DEGREES",
        help=f"strongest rotation either way (default: {effects.rotate})",
    )
    effect_options.add_argument(
        "--shift", type=fraction, metavar="SHARE",
        help=f"strongest shift, as a share of the image size (default: {effects.shift})",
    )
    effect_options.add_argument(
        "--scale", type=fraction, metavar="SHARE",
        help=f"strongest zoom in or out, as a share (default: {effects.scale})",
    )
    effect_options.add_argument(
        "--perspective", type=fraction, metavar="SHARE",
        help="farthest each corner moves for a perspective distortion, as a share of the image size "
             f"(default: {effects.perspective})",
    )
    effect_options.add_argument(
        "--brightness", type=fraction, metavar="SHARE",
        help=f"strongest brightness change up or down, as a share (default: {effects.brightness})",
    )
    effect_options.add_argument(
        "--contrast", type=fraction, metavar="SHARE",
        help=f"strongest contrast change up or down, as a share (default: {effects.contrast})",
    )
    effect_options.add_argument(
        "--warmth", type=fraction, metavar="SHARE",
        help="strongest color temperature change, red up and blue down by this share or the reverse "
             f"(default: {effects.warmth})",
    )
    effect_options.add_argument(
        "--blur", type=non_negative, metavar="PIXELS",
        help=f"strongest Gaussian blur, its sigma in pixels of the model input (default: {effects.blur})",
    )
    effect_options.add_argument(
        "--noise", type=non_negative, metavar="LEVEL",
        help=f"strongest noise, its standard deviation for pixel values from 0 to 1 (default: {effects.noise})",
    )
    effect_options.add_argument(
        "--jpeg-compress", type=jpeg_quality, metavar="QUALITY",
        help="lowest JPEG quality (1 to 100) for compression artefacts, drawn up to 100 "
             f"(default: {effects.jpeg_compress})",
    )
    learn_parser.set_defaults(handler=learn)

    identify_parser = commands.add_parser(
        "identify", help="classify images with a model from entify learn",
    )
    identify_parser.add_argument(
        "path", type=Path,
        help="image file or folder of images; images tagged cropped are used as they are, all others are cropped with "
             "the model's mask",
    )
    identify_parser.add_argument(
        "-m", "--model", type=Path, metavar="FOLDER",
        help=f"model folder (default: the newest models/{MODEL_PREFIX}<N>)",
    )
    identify_parser.add_argument("--top", type=positive, default=5, help="number of candidates to show (default: 5)")
    identify_parser.add_argument("--fp32", action="store_true", help="use the float model instead of the int8 one")
    identify_parser.set_defaults(handler=identify)

    collect_parser = commands.add_parser(
        "collect", help="take labelled photos with a phone in the browser, saved to one folder per label",
    )
    add_serve_options(collect_parser)
    collect_parser.add_argument(
        "--out", type=Path, default=DEFAULT_PHOTOS_OUT, metavar="FOLDER",
        help=f"folder for the photos (default: {shown(DEFAULT_PHOTOS_OUT)})",
    )
    collect_parser.add_argument(
        "--labels", type=Path, metavar="CSV",
        help="CSV with one label per row (first column), offered as suggestions and tracked in the progress list; "
             "without it labels are only typed in",
    )
    collect_parser.add_argument(
        "--tags", type=Path, metavar="JSON",
        help='JSON object of tag groups, each a list of tags to choose from, such as {"light": ["daylight", "lamp"]}; '
             "chosen tags are added to the file names, without it there are no tags",
    )
    collect_parser.add_argument(
        "--num-samples", type=positive, default=5, metavar="COUNT",
        help="photos wanted per label, for the progress list (default: 5)",
    )
    collect_parser.add_argument("--mask", help=mask_help("for the page and the file names"))
    collect_parser.add_argument(
        "-m", "--model", type=Path, metavar="FOLDER",
        help="model folder from entify learn that detects the object in the camera, so its label need not be typed; "
             "needs --labels",
    )
    collect_parser.add_argument(
        "--detect-confidence", type=fraction, default=0.85, metavar="PROBABILITY",
        help="probability the model's first guess needs in 3 frames in a row to count as detected (default: 0.85)",
    )
    collect_parser.set_defaults(handler=collect)

    test_parser = commands.add_parser(
        "test", help="show the top labels of one or more models from entify learn live on the phone camera",
    )
    test_parser.add_argument(
        "-m", "--model", type=Path, required=True, action="append", metavar="FOLDER",
        help="model folder from entify learn; give it more than once to compare models side by side",
    )
    test_parser.add_argument(
        "--labels", type=Path, metavar="CSV",
        help="CSV with one label per row (first column), suggested for the label shown (default: the models' labels)",
    )
    test_parser.add_argument("--fp32", action="store_true", help="use the float model instead of the int8 one")
    add_serve_options(test_parser)
    test_parser.set_defaults(handler=test)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.handler(args)
    except FileNotFoundError as error:
        raise SystemExit(f"entify: {error}")
