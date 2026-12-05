"""Compare the cube classifier (int8 and fp32) with the cube app's current descriptor matcher on real photos.

Photos are sorted into one folder per card, named after the card as in the model's pool.json (case-insensitive;
for double-faced and split cards the front face name is enough, since folder names cannot contain "//") or after
its Scryfall or oracle id. Every photo is treated like a camera frame of the app: the card-shaped guide in the
middle (80% of the frame) plus 10% margin is what both methods get. With --cropped the photos already are that crop.
"""
import argparse
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image

from entify import __version__
from entify.cube import descriptor
from entify.cube.identify import CardIdentifier, IdentifyError, latest_model
from entify.cube.paths import DATA_DIR, IMAGE_DIR
from entify.images import find_images, load_image
from entify.storage import PROJECT_ROOT

DEFAULT_OUT = PROJECT_ROOT / "outputs" / "card_scan_comparison.md"
TOP = 5
FRAME_SIZE = (1280, 720)
METHODS = ("model int8", "model fp32", "descriptor")


def photo_count(count):
    return f"{count} photo{'' if count == 1 else 's'}"


def label_lookup(cards):
    lookup = {}
    for card in cards:
        lookup[card["name"].split(" // ")[0].casefold()] = card["class_index"]
    for card in cards:
        lookup[card["name"].casefold()] = card["class_index"]
        lookup[card["scryfall_id"]] = card["class_index"]
        lookup[card["oracle_id"]] = card["class_index"]
    return lookup


def labelled_photos(folder, cards):
    lookup = label_lookup(cards)
    photos, unknown = [], []
    for card_folder in sorted(path for path in Path(folder).iterdir() if path.is_dir()):
        class_index = lookup.get(card_folder.name.casefold())
        images = find_images(card_folder)
        if class_index is None:
            unknown.append((card_folder.name, len(images)))
        else:
            photos += [(path, class_index) for path in images]
    return photos, unknown


def references(cards, manifest, candidates):
    entries = {entry["scryfall_id"]: entry for entry in manifest.values()}
    refs = []
    for card in cards:
        if not candidates[card["class_index"]]:
            continue
        for image in entries[card["scryfall_id"]]["images"]:
            with Image.open(DATA_DIR.parent / image) as picture:
                refs.append(descriptor.reference(picture, card["class_index"], card["oracle_id"]))
    return refs


def camera_frame(path, downscale):
    image = Image.fromarray(load_image(path))
    if downscale:
        frame = FRAME_SIZE if image.width >= image.height else FRAME_SIZE[::-1]
        image.thumbnail(frame, Image.Resampling.BILINEAR)
    return image


def frame_regions(image, cropped):
    """The guide in the photo and the crop both methods get (guide plus the app's search margin)."""
    if cropped:
        share = 1 + 2 * descriptor.SEARCH_MARGIN
        guide = descriptor.Rect(image.width * descriptor.SEARCH_MARGIN / share,
                                image.height * descriptor.SEARCH_MARGIN / share,
                                image.width / share, image.height / share)
    else:
        guide = descriptor.guide_rect(image.width, image.height)
    margin_x, margin_y = guide.w * descriptor.SEARCH_MARGIN, guide.h * descriptor.SEARCH_MARGIN
    box = (max(0, round(guide.x - margin_x)), max(0, round(guide.y - margin_y)),
           min(image.width, round(guide.x + guide.w + margin_x)),
           min(image.height, round(guide.y + guide.h + margin_y)))
    return guide, box


def run(photos, identifiers, refs, mask, cropped, downscale):
    rows = []
    timings = {method: 0.0 for method in METHODS}
    warmup = np.zeros((64, 64, 3), dtype=np.uint8)
    for identifier in identifiers.values():
        identifier.identify(warmup, TOP, mask)
    for path, truth in photos:
        image = camera_frame(path, downscale and not cropped)
        pixels = np.asarray(image)
        guide, box = frame_regions(image, cropped)
        crop = pixels[box[1]:box[3], box[0]:box[2]]
        row = {"photo": path, "truth": truth}
        for method, identifier in identifiers.items():
            start = time.perf_counter()
            ranked = identifier.identify(crop, TOP, mask)
            timings[method] += time.perf_counter() - start
            row[method] = [(card["class_index"], probability) for probability, card in ranked]
        start = time.perf_counter()
        ranked = descriptor.scan(image, refs, guide)
        timings["descriptor"] += time.perf_counter() - start
        row["descriptor"] = [(ref.class_index, score) for score, ref in ranked[:TOP]]
        row["confident"] = descriptor.confident(ranked)
        rows.append(row)
    return rows, {method: seconds / max(1, len(photos)) * 1000 for method, seconds in timings.items()}


def summary(rows, method):
    top1 = sum(bool(row[method]) and row[method][0][0] == row["truth"] for row in rows)
    top5 = sum(row["truth"] in [index for index, _ in row[method]] for row in rows)
    return top1, top5


def write_report(args, model_dir, cards, rows, timings, unknown, outside, candidates):
    names = {card["class_index"]: card["name"] for card in cards}
    source = json.loads((model_dir / "pool.json").read_text(encoding="utf-8"))["source"]
    count = len(rows)
    settings = [
        ("Date", date.today().isoformat()),
        ("Entify version", __version__),
        ("Model", f"`{model_dir.name}` ({len(cards)} classes, pool `{source}`)"),
        ("Photos", f"{count} in `{Path(args.photos).name}`, {len({row['truth'] for row in rows})} different cards"),
        ("Crop", "photos are the app's crop already" if args.cropped
         else "app guide (80% of the frame, card-shaped, centered) plus 10% margin"),
        ("Photo size", "as taken" if args.cropped or not args.downscale
         else f"shrunk to fit {FRAME_SIZE[0]}x{FRAME_SIZE[1]} (the app's camera frame) before cropping"),
        ("Candidates", f"cards now in {', '.join(args.cube)} ({int(candidates.sum())})" if args.cube
         else f"all cards of the pool ({len(cards)})"),
        ("Descriptor references", "the same card images as the model (German where available), described at "
                                  f"{descriptor.REF_WIDTH} px width and quantized like the app's cache"),
    ]
    lines = [
        "# Card scan comparison: cube classifier vs. descriptor matcher",
        "",
        "| Setting | Value |",
        "|---|---|",
        *[f"| {name} | {value} |" for name, value in settings],
        "",
        "| Method | Top-1 | Top-5 | Time per photo (ms) |",
        "|---|---|---|---|",
    ]
    for method in METHODS:
        top1, top5 = summary(rows, method)
        lines.append(f"| {method} | {top1}/{count} ({top1 / max(1, count):.1%}) | {top5}/{count} "
                     f"({top5 / max(1, count):.1%}) | {timings[method]:.1f} |")
    confident = [row for row in rows if row["confident"]]
    correct = sum(row["descriptor"][0][0] == row["truth"] for row in confident)
    lines += [
        "",
        f"Descriptor single-frame decisions (score >= {descriptor.MATCH_SCORE}, margin >= {descriptor.MATCH_MARGIN}; "
        f"the app additionally needs 3 such frames in a row): {len(confident)} of {count} photos, {correct} of them "
        "correct.",
        "",
        "Times: one CPU process; the model times include preprocessing, the descriptor times the 27 candidate "
        "positions and the ranking against all references.",
    ]
    if unknown or outside:
        lines += ["", "## Photos not counted", ""]
        lines += [f"- folder `{name}`: {photo_count(images)}, no card of the pool has this name or id"
                  for name, images in unknown]
        lines += [f"- `{path.parent.name}/{path.name}`: {names[truth]} is not a candidate" for path, truth in outside]
    wrong = [row for row in rows if any(row[method][:1] and row[method][0][0] != row["truth"] for method in METHODS)]
    if wrong:
        lines += ["", "## Misidentified photos", "",
                  "| Photo | Card | Model int8 | Model fp32 | Descriptor |", "|---|---|---|---|---|"]
        for row in wrong:
            cells = []
            for method in METHODS:
                index, score = row[method][0] if row[method] else (None, 0)
                mark = "" if index == row["truth"] else " (wrong)"
                cells.append(f"{names.get(index, '-')} {score:.2f}{mark}")
            lines.append(f"| `{row['photo'].parent.name}/{row['photo'].name}` | {names[row['truth']]} | "
                         + " | ".join(cells) + " |")
    lines += ["", "Model scores are softmax probabilities, descriptor scores weighted correlations (at most 1)."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("photos", type=Path, help="folder with one subfolder of photos per card")
    parser.add_argument("-m", "--model", type=Path, help="cube model folder (default: the newest models/cube_<N>)")
    parser.add_argument("--cube", action="append", metavar="SLUG",
                        help="only cards now in this cube are candidates, for both methods; repeat for several cubes "
                             "(default: all cards of the pool)")
    parser.add_argument("--cropped", action="store_true",
                        help="the photos already are the app's crop (guide plus 10%% margin)")
    parser.add_argument("--no-downscale", dest="downscale", action="store_false",
                        help=f"use the photos at full resolution (default: shrink them to fit {FRAME_SIZE[0]}x"
                             f"{FRAME_SIZE[1]}, or {FRAME_SIZE[1]}x{FRAME_SIZE[0]} for portrait photos, like the app's "
                             "camera frame)")
    parser.add_argument("--images", type=Path, default=IMAGE_DIR, help="folder with the card images and manifest.json")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="markdown report to write")
    args = parser.parse_args()

    try:
        model_dir = Path(args.model or latest_model())
        identifiers = {"model int8": CardIdentifier(model_dir), "model fp32": CardIdentifier(model_dir, int8=False)}
        mask = identifiers["model int8"].mask(args.cube) if args.cube else None
    except IdentifyError as error:
        raise SystemExit(f"compare_card_scan: {error}")
    cards = identifiers["model int8"].pool["cards"]
    manifest = json.loads((args.images / "manifest.json").read_text(encoding="utf-8"))
    known = {entry["scryfall_id"] for entry in manifest.values()}
    stale = [card["name"] for card in cards if card["scryfall_id"] not in known]
    if stale:
        raise SystemExit(f"compare_card_scan: the card images do not belong to this model's pool ({len(stale)} "
                         f"differ, e.g. {stale[0]}); fetch them again with entify learn")
    candidates = np.ones(len(cards), dtype=bool) if mask is None else mask

    photos, unknown = labelled_photos(args.photos, cards)
    outside = [(path, truth) for path, truth in photos if not candidates[truth]]
    photos = [(path, truth) for path, truth in photos if candidates[truth]]
    for name, images in unknown:
        print(f"unknown card folder: {name} ({photo_count(images)})")
    if outside:
        print(f"{photo_count(len(outside))} of cards that are not candidates left out")
    if not photos:
        raise SystemExit("compare_card_scan: no photos of candidate cards")
    print(f"Describing the references of {int(candidates.sum())} cards")
    refs = references(cards, manifest, candidates)
    print(f"Comparing on {len(photos)} photos")
    rows, timings = run(photos, identifiers, refs, mask, args.cropped, args.downscale)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = write_report(args, model_dir, cards, rows, timings, unknown, outside, candidates)
    args.out.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
