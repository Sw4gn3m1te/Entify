import argparse
from pathlib import Path

from entify.classification.collection.collect import DEFAULT_OUT as DEFAULT_PHOTOS_OUT
from entify.classification.mask import DEFAULT_MASK, get_builtin_masks, parse_size
from entify.classification.paths import MODEL_PREFIX, REPORT_FILE
from entify.classification.training.settings import TrainSettings

from .common import add_serve_options, bounded, check_certificate, display_path, exits_on, fraction, needs_extra, \
    non_negative, non_negative_int, positive, require_image_paths

ROCM_HINT = " (for AMD GPUs on Windows see scripts/install_rocm_torch.ps1)"

# Options of entify learn that set a TrainSettings or Effects field of the same name: type, metavar and help, in which
# {default} is the field's default. A bool type is a flag.
SETTING_OPTIONS = {
    "batch": (positive, None, "batch size (default: {default})"),
    "views": (positive, None, "how often each training image is used per epoch on average, each time with other "
                              "effects; sets the steps per epoch (default: {default})"),
    "head_epochs": (non_negative_int, None, "epochs that train only the embedding neck and class head "
                                            "(default: {default})"),
    "tune_epochs": (non_negative_int, None, "epochs that also train the upper backbone (default: {default})"),
    "head_lr": (non_negative, None, "learning rate of the head (default: {default})"),
    "backbone_lr": (non_negative, None, "learning rate while fine-tuning the backbone (default: {default})"),
    "seed": (int, None, "training seed (default: {default})"),
    "device": (str, None, "torch device, e.g. cuda or cpu (default: the GPU if available)"),
}
EFFECT_OPTIONS = {
    "flip": (bool, None, "mirror half of the images left to right (off by default: wrong for text and cards)"),
    "rotate": (non_negative, "DEGREES", "strongest rotation either way (default: {default})"),
    "shift": (fraction, "SHARE", "strongest shift, as a share of the image size (default: {default})"),
    "scale": (fraction, "SHARE", "strongest zoom in or out, as a share (default: {default})"),
    "perspective": (fraction, "SHARE", "farthest each corner moves for a perspective distortion, as a share of the "
                                       "image size (default: {default})"),
    "brightness": (fraction, "SHARE", "strongest brightness change up or down, as a share (default: {default})"),
    "contrast": (fraction, "SHARE", "strongest contrast change up or down, as a share (default: {default})"),
    "warmth": (fraction, "SHARE", "strongest color temperature change, red up and blue down by this share or the "
                                  "reverse (default: {default})"),
    "blur": (non_negative, "PIXELS", "strongest Gaussian blur, its sigma in pixels of the model input "
                                     "(default: {default})"),
    "noise": (non_negative, "LEVEL", "strongest noise, its standard deviation for pixel values from 0 to 1 "
                                     "(default: {default})"),
    "jpeg_compress": (bounded(int, 0, 100), "QUALITY", "lowest JPEG quality (1 to 100) for compression artifacts, "
                                                        "drawn up to 100 (default: {default})"),
}


def learn(args):
    with needs_extra("classify", "Learning", ROCM_HINT):
        from entify.classification.training.learn import learn as learn_model
    if not args.start.is_file():
        raise SystemExit(f"entify: {args.start} not found")
    # Only the options given: a continued run keeps the settings it was started with.
    options = {name: getattr(args, name) for name in (*SETTING_OPTIONS, *EFFECT_OPTIONS)
               if getattr(args, name) is not None}
    if args.size:
        options["height"], options["width"] = args.size
    with exits_on(OSError, ValueError):
        out, files = learn_model(args.labels, args.training_data, args.start, options, args.mask, args.test_data,
                                 args.skip_no_data, args.out)
    print(f"\nModel written to {out}, report in {out / REPORT_FILE}")
    for label, file in files.items():
        print(f"  {label}: {file['size_mb']:.1f} MB, {file['latency_ms']:.1f} ms per image on one CPU thread")


def identify(args):
    with needs_extra("classify", "Identifying images"):
        from entify.classification.inference.identify import Identifier, get_latest_model

    with exits_on(ValueError):
        identifier = Identifier(args.model or get_latest_model(), int8=not args.fp32)
    print(f"Model {identifier.model_dir}, mask {identifier.mask.name}")
    for path in require_image_paths(args):
        print(f"\n{path.name}:")
        for rank, (probability, class_index) in enumerate(identifier.identify_file(path, args.top), 1):
            print(f"  {rank}. {probability:6.1%}  {identifier.labels[class_index]}")


def collect(args):
    from entify.classification.collection.collect import run_collect

    check_certificate(args)
    with needs_extra("classify", "Detecting with a model" if args.model else "Serving the photo page"), \
            exits_on(ValueError):
        run_collect(args.host, args.port, args.out, args.labels, args.tags, args.num_samples, args.mask, args.model,
                    args.detect_confidence, args.cert, args.key)


def test(args):
    check_certificate(args)
    with needs_extra("classify", "Testing"):
        from entify.classification.inference.tester import run_test
    with exits_on(OSError, ValueError):
        run_test(args.model, args.labels, args.fp32, args.host, args.port, args.cert, args.key)


def input_size(text):
    try:
        return parse_size(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error))


def mask_help(command):
    return (f"kind of object: the guide over the camera and the crop the model gets, {command}; one of "
            f"{', '.join(get_builtin_masks())} or the path of a mask file (default: {DEFAULT_MASK})")


def add_options(parser, table, defaults):
    for name, (kind, metavar, help) in table.items():
        flag = "--" + name.replace("_", "-")
        help = help.format(default=getattr(defaults, name))
        if kind is bool:
            parser.add_argument(flag, action="store_true", default=None, help=help)
        else:
            parser.add_argument(flag, type=kind, metavar=metavar, help=help)


def add_parsers(commands):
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
    add_options(learn_parser, SETTING_OPTIONS, defaults)
    learn_parser.add_argument(
        "--out", type=Path, metavar="FOLDER",
        help=f"folder for the model (default: models/{MODEL_PREFIX}<N>, or the folder of a continued run); the "
             "training state is saved there as checkpoint.pt after every epoch",
    )
    effect_options = learn_parser.add_argument_group(
        "effects", "random changes to the training images, each drawn anew for every use; 0 turns an effect off",
    )
    add_options(effect_options, EFFECT_OPTIONS, defaults.effects)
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
        help=f"folder for the photos (default: {display_path(DEFAULT_PHOTOS_OUT)})",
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
