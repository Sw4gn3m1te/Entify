import argparse
from pathlib import Path

from entify.detection.inference.pipeline import make_find_function, predict_dataset, process_images
from entify.detection.models import DEFAULT_MODEL, ModelError, load_model

from .common import exits_on, fraction, non_negative, non_negative_int, port, positive, require_image_paths

DEFAULT_CSV = Path("outputs/results.csv")
DEFAULT_OUT = Path("outputs")
DEFAULT_DATASET = Path("data/coco_subset")
DEFAULT_COMPARISON_OUT = Path("outputs/comparison")
DEFAULT_CHECK_DIR = Path("checks")
DEFAULT_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
ALL_SORTS = "*"


def model_from(args, spec, confidence):
    with exits_on(ModelError, ValueError):
        return load_model(spec, args.labels, confidence, args.overlap, args.min_area, args.verbose)


def open_model(args, confidence):
    print(f"Loading model {args.model}")
    model = model_from(args, args.model, confidence)
    if args.tile and model.kind != "boxes":
        # Segmentation models lose the surrounding context in small tiles and then mislabel whole regions.
        raise SystemExit("entify: --tile only works with box models, not with segmentation models")
    return model


def make_find_function_from_args(args, model):
    """find(image) of the model with the --tile, --overlap and --sharpen options."""
    return make_find_function(model, args.tile, args.overlap, args.sharpen)


def check_categories(model, names):
    valid = model.selectable_categories
    unknown = [name for name in names if name not in valid]
    if unknown:
        raise SystemExit(
            f"entify: argument -s/--sort: invalid choice: {', '.join(map(repr, unknown))} for model {model.name} "
            f"(choose from {ALL_SORTS}, {', '.join(sorted(valid))})"
        )


def save_csv(counts, path):
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        counts.to_csv(path, index=False)
        print(f"\nCounts written to {path}")


def count(args):
    paths = require_image_paths(args)
    model = open_model(args, args.confidence)
    counts = process_images(make_find_function_from_args(args, model), paths, model.categories,
                            lambda path, image, detections: f"{len(detections.labels)} objects")
    print()
    totals = counts.groupby("category")["count"].sum().sort_values(ascending=False)
    print(totals.to_string() if not counts.empty else "No objects detected.")
    save_csv(counts, args.csv)


def mark(args):
    from entify.detection.inference.marking import render_marked_image, save_figure

    paths = require_image_paths(args)
    model = open_model(args, args.confidence)
    all_sorts = ALL_SORTS in args.sort
    sorts = list(model.selectable_categories) if all_sorts else list(dict.fromkeys(args.sort))
    check_categories(model, sorts)
    model.select(None if all_sorts else sorts)
    suffix = "all" if all_sorts else "_".join(sort.replace(" ", "_") for sort in sorts)

    def save_marked(path, image, detections):
        groups = [(sort, detections.only(model.label_of[sort])) for sort in sorts]
        if all_sorts:
            groups = [(sort, selected) for sort, selected in groups if len(selected.labels)]
        target = args.out.joinpath(f"{path.stem}_{suffix}.jpg")
        save_figure(render_marked_image(image, groups, args.print_confidence, args.dim), target)
        found = ", ".join(f"{len(selected.labels)} {sort}" for sort, selected in groups) or "nothing found"
        return f"{found} -> {target}"

    counts = process_images(make_find_function_from_args(args, model), paths, model.categories, save_marked)
    save_csv(counts, args.csv)


def compare(args):
    from entify.detection.inference import comparison

    truth, files = comparison.load_ground_truth(args.path.joinpath("annotations.json"))
    thresholds = sorted(set(args.thresholds))
    model = open_model(args, thresholds[0])
    predictions = predict_dataset(make_find_function_from_args(args, model), args.path, files, thresholds)

    summary, by_category, true, predicted = comparison.compute_count_comparison(truth, predictions, thresholds,
                                                                                model.categories)
    best = comparison.get_best_threshold(summary)
    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out.joinpath("summary.csv"), index=False)
    by_category.to_csv(args.out.joinpath("errors_by_category.csv"), index=False)
    comparison.plot_error_by_threshold(summary, args.out.joinpath("error_by_threshold.png"))
    comparison.plot_predicted_vs_true(true, predicted[best], best, args.out.joinpath("predicted_vs_true.png"))

    print()
    print(comparison.get_rounded_summary(summary).to_string(index=False))
    print(f"\nLowest counting error at threshold {best:.2f}. Largest errors there:")
    print(comparison.get_worst_categories(by_category, best).to_string(index=False))
    print(f"\nResults written to {args.out}")


def check(args):
    from entify.detection.annotation.app import run_check

    paths = require_image_paths(args)
    model = open_model(args, args.confidence)
    scope = None if not args.sort or ALL_SORTS in args.sort else list(dict.fromkeys(args.sort))
    if scope:
        check_categories(model, scope)
    out = args.out or DEFAULT_CHECK_DIR.joinpath(args.path.stem if args.path.is_file() else args.path.resolve().name)
    find = make_find_function_from_args(args, model)
    run_check(paths, model, find, out, args.port, not args.no_browser, args.verbose, scope)


def tune(args):
    from entify.detection.training.tune import TuneSettings, checked_samples, fine_tune

    checked = checked_samples(args.path)
    if not checked:
        raise SystemExit(f"entify: no image in {args.path} is ticked as checked (the checkbox in entify check)")
    model = open_model(args, args.confidence)
    settings = TuneSettings(
        epochs=args.epochs, learning_rate=args.lr, freeze_backbone=not args.unfreeze_all, mix_coco=args.mix_coco,
        check_coco=args.check_coco, coco=args.coco, val_split=args.val_split, seed=args.seed,
        confidence=args.confidence,
    )
    with exits_on(ValueError):
        _, report = fine_tune(
            model, args.path, checked, settings, lambda path: model_from(args, path, args.confidence),
            lambda tuned: make_find_function_from_args(args, tuned), args.out,
        )
    print("\n" + report)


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
        "--min-area", type=non_negative_int, metavar="PIXELS",
        help="segmentation models: smallest region in pixels that counts as an object (default: 0.05%% of the image area)",
    )
    parser.add_argument(
        "-t", "--tile", action="store_true",
        help="detect in overlapping 640 px tiles to find small objects in large images",
    )
    parser.add_argument(
        "--sharpen", type=non_negative, nargs="?", const=1.0, metavar="AMOUNT",
        help="sharpen images before detection with an unsharp mask (default amount: 1.0)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="show TensorFlow and KerasHub log messages")


def add_confidence_option(parser, help):
    parser.add_argument("-c", "--confidence", type=fraction, default=0.5, help=f"{help} (default: 0.5)")


def add_parsers(commands):
    model_options = argparse.ArgumentParser(add_help=False)
    add_model_options(model_options)

    input_options = argparse.ArgumentParser(add_help=False)
    input_options.add_argument("path", type=Path, help="image file or folder of images")
    add_confidence_option(input_options, "minimum confidence score of a detection")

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
    check_parser.add_argument("--port", type=port, default=8123, help="local port of the web app (default: 8123)")
    check_parser.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    check_parser.set_defaults(handler=check)

    tune_parser = commands.add_parser(
        "tune", parents=[model_options],
        help="fine-tune an object detector on the corrections from entify check",
    )
    tune_parser.add_argument("path", type=Path, help="check folder with annotations.json")
    add_confidence_option(tune_parser, "confidence used for the before/after counting check")
    tune_parser.add_argument("--epochs", type=positive, default=5, help="passes over the training images (default: 5)")
    tune_parser.add_argument("--lr", type=non_negative, default=1e-5, help="learning rate (default: 1e-5)")
    tune_parser.add_argument(
        "--mix-coco", type=non_negative_int, default=50, metavar="COUNT",
        help="COCO images mixed into training so the model keeps its other categories (default: 50)",
    )
    tune_parser.add_argument(
        "--check-coco", type=non_negative_int, default=20, metavar="COUNT",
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
