import argparse
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from entify import __version__
from entify.cube.paths import POOL_FILE
from entify.cube.pool import PoolError, write_pool
from entify.cube.settings import TrainSettings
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


def pool(args):
    try:
        result = write_pool(args.database, args.out)
    except PoolError as error:
        raise SystemExit(f"entify: {error}")
    print(f"{len(result['cards'])} cards in the learn pool from {len(result['cubes'])} cubes "
          f"and {len(result['key_dates'])} key dates, written to {args.out}")
    for cube in result["cubes"]:
        slug = cube["slug"]
        in_history = sum(slug in card["cubes"] for card in result["cards"])
        current = sum(slug in card["current"] for card in result["cards"])
        print(f"  {slug}: {in_history} cards over its history, {current} now")
    missing = sum(not card["set_code"] for card in result["cards"])
    if missing:
        print(f"{missing} cards have no printing details in the database (see the warnings above)")


def learn(args):
    try:
        from entify.cube.learn import learn as learn_model
    except ModuleNotFoundError as error:
        raise SystemExit(f'entify: {error}. Learning needs extra packages: pip install -e ".[cube]" '
                         "(for AMD GPUs on Windows see scripts/install_rocm_torch.ps1)")
    from entify.cube.scryfall import fetch_card_images

    if not args.no_fetch:
        manifest = fetch_card_images(args.pool)
        fallbacks = sum(entry["lang"] != "de" for entry in manifest.values())
        print(f"{len(manifest)} card images ready, {fallbacks} of them English fallbacks")
    height, width = args.size
    settings = TrainSettings(
        height=height, width=width, batch=args.batch, steps=args.steps, head_epochs=args.head_epochs,
        tune_epochs=args.tune_epochs, head_lr=args.head_lr, backbone_lr=args.backbone_lr, seed=args.seed,
        device=args.device or "",
    )
    try:
        out, files = learn_model(settings, args.pool, args.out)
    except ValueError as error:
        raise SystemExit(f"entify: {error}")
    print(f"\nModel written to {out}, report in {out / 'report.md'}")
    for label, file in files.items():
        print(f"  {label}: {file['size_mb']:.1f} MB, {file['latency_ms']:.1f} ms per image on one CPU thread")


def identify(args):
    try:
        from entify.cube.identify import CardIdentifier, IdentifyError, latest_model
    except ModuleNotFoundError as error:
        raise SystemExit(f'entify: {error}. Identifying cards needs extra packages: pip install -e ".[cube]"')

    try:
        identifier = CardIdentifier(args.model or latest_model(), int8=not args.fp32)
        mask = identifier.mask(args.cube_state) if args.cube_state else None
    except IdentifyError as error:
        raise SystemExit(f"entify: {error}")
    scope = f", cards in {', '.join(args.cube_state)}" if mask is not None else ""
    print(f"Model {identifier.model_dir}{scope}")
    for path in image_paths(args):
        print(f"\n{path.name}:")
        for rank, (probability, card) in enumerate(identifier.identify(load_image(path), args.top, mask), 1):
            print(f"  {rank}. {probability:6.1%}  {card['name']}  ({card['scryfall_id']})")


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not at least 1")
    return value


def shown(path):
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path


def card_size(text):
    try:
        height, width = (int(value) for value in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text} is not a size like 448x320")
    if height % 32 or width % 32:
        raise argparse.ArgumentTypeError(f"{text}: height and width must be multiples of 32")
    return height, width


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

    pool_parser = commands.add_parser(
        "pool", help="collect the cards a cube classifier learns from the history of a cube app database",
    )
    pool_parser.add_argument(
        "database", type=Path,
        help="cube.sqlite of the cube app, opened read-only; use a copy or stop the app first",
    )
    pool_parser.add_argument(
        "-o", "--out", type=Path, default=POOL_FILE, help=f"pool file to write (default: {shown(POOL_FILE)})",
    )
    pool_parser.set_defaults(handler=pool)

    defaults = TrainSettings()
    learn_parser = commands.add_parser(
        "learn", help="train a card classifier for the cube pool from German card images (downloaded from Scryfall)",
    )
    learn_parser.add_argument(
        "--pool", type=Path, default=POOL_FILE, help=f"pool file from entify pool (default: {shown(POOL_FILE)})",
    )
    learn_parser.add_argument(
        "--size", type=card_size, default=(defaults.height, defaults.width), metavar="HxW",
        help=f"model input size, multiples of 32 (default: {defaults.height}x{defaults.width})",
    )
    learn_parser.add_argument(
        "--batch", type=int, default=defaults.batch, help=f"batch size (default: {defaults.batch})",
    )
    learn_parser.add_argument(
        "--steps", type=int, default=defaults.steps, help=f"batches per epoch (default: {defaults.steps})",
    )
    learn_parser.add_argument(
        "--head-epochs", type=int, default=defaults.head_epochs,
        help=f"epochs that train only the embedding neck and class head (default: {defaults.head_epochs})",
    )
    learn_parser.add_argument(
        "--tune-epochs", type=int, default=defaults.tune_epochs,
        help=f"epochs that also train the upper backbone (default: {defaults.tune_epochs})",
    )
    learn_parser.add_argument(
        "--head-lr", type=float, default=defaults.head_lr,
        help=f"learning rate of the head (default: {defaults.head_lr})",
    )
    learn_parser.add_argument(
        "--backbone-lr", type=float, default=defaults.backbone_lr,
        help=f"learning rate while fine-tuning the backbone (default: {defaults.backbone_lr})",
    )
    learn_parser.add_argument(
        "--seed", type=int, default=defaults.seed, help=f"training seed (default: {defaults.seed})",
    )
    learn_parser.add_argument("--device", help="torch device, e.g. cuda or cpu (default: the GPU if available)")
    learn_parser.add_argument("--no-fetch", action="store_true", help="use the card images already downloaded")
    learn_parser.add_argument(
        "--out", type=Path, metavar="FOLDER", help="folder for the model (default: models/cube_<N>)",
    )
    learn_parser.set_defaults(handler=learn)

    identify_parser = commands.add_parser(
        "identify", help="identify cube cards in photos with a model from entify learn",
    )
    identify_parser.add_argument("path", type=Path, help="image file or folder of images, each showing one card")
    identify_parser.add_argument(
        "-m", "--model", type=Path, metavar="FOLDER", help="model folder (default: the newest models/cube_<N>)",
    )
    identify_parser.add_argument("--top", type=positive, default=5, help="number of candidates to show (default: 5)")
    identify_parser.add_argument(
        "--cube-state", action="append", metavar="SLUG",
        help="only consider cards in the current state of this cube, e.g. main (slug from the model's pool.json); "
             "repeat for several cubes",
    )
    identify_parser.add_argument("--fp32", action="store_true", help="use the float model instead of the int8 one")
    identify_parser.set_defaults(handler=identify)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.handler(args)
    except FileNotFoundError as error:
        raise SystemExit(f"entify: {error}")
