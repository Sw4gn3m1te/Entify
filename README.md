# Entify

Count, mark and classify objects in images. Entify detects and counts objects with pretrained detectors, lets you correct and fine-tune them in the browser, and trains image classifiers from photos taken with your phone.

### Features
- **Detection:** count the 80 COCO categories with a pretrained D-FINE detector ([`count`](#count)), mark chosen categories with boxes or masks ([`mark`](#mark)), and use your own Keras models ([Using your own model](#using-your-own-model)).
- **Large images:** tiling scans overlapping 640 px tiles to find small objects; optional sharpening for soft photos.
- **Ground truth:** compare counts with COCO annotations across thresholds ([`compare`](#compare)).
- **Correct and fine-tune:** fix detections in a browser app with Segment Anything snapping ([`check`](#check)), then fine-tune the detector on them ([`tune`](#tune)).
- **Image classifier:**
  - take labelled photos with your phone ([`collect`](#collect))
  - train a classifier with random image effects on the GPU, exported as ONNX ([`learn`](#learn))
  - classify images ([`identify`](#identify))
  - compare models live on the phone camera ([`test`](#test))
  - a [mask](#masks) chooses the kind of object (cards, people, animals, whole frame or your own) and with it the camera guide and the crop.
- **Test data and benchmarks:** reproducible COCO subsets and Wikimedia photos with licences recorded.

## Tech stack

Entify has two parts. They share the command line and a few helpers, but no models or framework.

| | Detection | Classification |
|---|---|---|
| Purpose | where objects are and how many | which object it is, e.g. which card |
| Commands | `count`, `mark`, `compare`, `check`, `tune` | `collect`, `learn`, `identify`, `test` |
| Models | pretrained D-FINE, DeepLabV3 and Segment Anything, fine-tuned with `tune` | EfficientNet-Lite0, trained on your photos |
| Framework | TensorFlow / Keras with KerasHub | PyTorch, exported to ONNX and run with ONNX Runtime |
| Data | COCO annotations | one image folder per label, cropped with a [mask](#masks) |
| Install | always | `classify` extra |

- **Detection uses KerasHub:** it ships D-FINE with COCO weights and a Keras fine-tuning path, as well as DeepLabV3 and Segment Anything.
- **Classification uses PyTorch:** its ONNX export with int8 quantization gives a small, fast model (about 4 MB and 20–30 ms per image on one CPU thread) that runs with ONNX Runtime alone, without Entify. The [base models](#learn) are PyTorch weights.
- **Keeping the frameworks apart:** detection commands never load PyTorch, and classification commands never load TensorFlow. Each command starts faster, and detection works without the `classify` extra.
- **Shared:** NumPy and Pillow. Detection also uses SciPy, Pandas and Matplotlib. The web pages (`check`, `collect`, `test`) are served with FastAPI and use plain JavaScript.

## Setup

Requires Python 3.12+.

```bash
git clone https://github.com/Sw4gn3m1te/Entify.git
cd Entify
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .                 # detection
pip install -e ".[classify]"     # + collect, learn, identify, test
entify --version
entify count photos/             # first run downloads the detector
```

On Windows with an AMD GPU, `scripts/install_rocm_torch.ps1` installs a ROCm build of PyTorch for `learn`.
Detector presets download on first use to `models/<preset>_v<version>/`. Delete the folder to download again.

## Usage

```bash
entify count PATH [options]                       # detect and count objects
entify mark PATH -s CATEGORY [...] [options]      # mark chosen categories
entify compare [DATASET] [options]                # counts vs COCO ground truth
entify check PATH [options]                       # correct detections in the browser
entify tune CHECK_FOLDER [options]                # fine-tune the detector on corrections
entify collect [options]                          # take labelled photos with a phone
entify learn --labels CSV --training-data FOLDER --in FILE [options]  # train a classifier
entify identify PATH [options]                    # classify images
entify test -m FOLDER [-m FOLDER ...] [options]   # models live on the phone camera
```

`entify <command> --help` lists every option. `python main.py` and `python -m entify` work the same way.

### Typical workflows

- **Improve the detector:** [`check`](#check) a folder to correct the detections, [`tune`](#tune) on the check folder, then [`compare`](#compare) the check folder with `-m models/<model>_ft1` and with the original model.
- **Train a classifier:** [`collect`](#collect) photos per label, [`learn`](#learn) a model from them, then [`identify`](#identify) images or [`test`](#test) the model live on the phone. With `collect -m`, the model fills in labels while you take more photos.

## Detection

### Options

These options work with `count`, `mark`, `compare`, `check` and `tune`.

| Argument | Long form | Description |
|---|---|---|
| `-m` | `--model` | KerasHub preset, model folder, `.keras` file or SavedModel (default: `dfine_small_coco`) |
| – | `--labels` | Category names for unknown models: text file (one per line) or JSON list |
| `-o` | `--overlap` | Maximum overlap (IoU) of two detections, 0–1 (default: 0.5) |
| – | `--min-area` | Segmentation models: smallest region counted as an object, in pixels (default: 0.05 % of the image) |
| `-t` | `--tile` | Also detect in overlapping 640 px tiles (slower, box models only, best for large scenes) |
| – | `--sharpen` | Unsharp mask before detection, optional amount (default: 1.0) |
| `-v` | `--verbose` | Show TensorFlow / KerasHub logs |

`--csv` and `--sharpen` take an optional value, so put them after `PATH`.

### count

Counts objects per category, per image and in total.

| Argument | Long form | Description |
|---|---|---|
| `PATH` | – | Image file or folder |
| `-c` | `--confidence` | Minimum detection score, 0–1 (default: 0.5) |
| – | `--csv` | Write results to CSV (default file: `outputs/results.csv`) |

```bash
entify count photos/ -c 0.3 --csv outputs/counts.csv
entify count photos/ -t --sharpen 1.5
```

### mark

Draws boxes or masks around the chosen categories and saves the marked images. It counts the objects as `count` does.

| Argument | Long form | Description |
|---|---|---|
| `PATH` | – | Image file or folder |
| `-s` | `--sort` | Required: categories to mark, `*` for all (Git Bash: `'*'`). Use `-s bird car` or `-s bird -s car`, and quote names with spaces |
| `-c` | `--confidence` | Minimum detection score (default: 0.5) |
| – | `--print-confidence` | Show each object's score |
| – | `--dim` | Darken everything outside the objects |
| – | `--csv` | Write results to CSV |
| – | `--out` | Output folder (default: `outputs`) |

Each object is labelled with the selected category it scores highest for. Images narrower than 2560 px are upscaled so the labels stay sharp.

```bash
entify mark photos/ -s person --out outputs/people
entify mark photos/ -s '*' --dim
entify mark photos/ -m deeplab_v3_plus_resnet50_pascalvoc -s person
```

### compare

Compares predicted counts with COCO-format ground truth at several thresholds, and prints and saves tables and plots. The ground truth can be a subset from [`fetch_coco_subset.py`](#test-images) or a [check](#check) folder.

| Argument | Long form | Description |
|---|---|---|
| `DATASET` | – | Folder with `images/` and `annotations.json` (default: `data/coco_subset`) |
| – | `--thresholds` | Thresholds to compare (default: `0.3 … 0.8`) |
| – | `--out` | Output folder (default: `outputs/comparison`) |

```bash
entify compare checks/photos --thresholds 0.4 0.5 0.6
```

### check

Opens http://127.0.0.1:8123, which shows one image at a time with the model's boxes. Corrections are saved as COCO annotations in `checks/<name>/annotations.json`, so the folder works directly with `entify compare`. Reopening the folder continues where you left off.

| Argument | Long form | Description |
|---|---|---|
| `PATH` | – | Image file or folder |
| `-s` | `--sort` | Only check these categories; the others keep the model's detections |
| `-c` | `--confidence` | Minimum detection score (default: 0.5) |
| – | `--out` | Folder for `annotations.json` (default: `checks/<name of PATH>`) |
| – | `--port` | Port (default: 8123) |
| – | `--no-browser` | Don't open the browser |

| Action | How |
|---|---|
| Reject / restore a detection | select it, `Delete` or Reject |
| Add a missed object | drag a box (`Shift` + drag always draws) |
| Pick a category | `L`, type to search, `↑`/`↓`, `Enter` |
| Move / resize a box | drag it or its handles |
| Tighten a box | `S` or Snap (Segment Anything) |
| Show only some categories | `F` or Show |
| Mark the image as fully checked | `C` or the checkbox |
| Undo, save, next / previous | `Ctrl+Z`, `Ctrl+S`, `→` / `←` |
| Zoom, pan | wheel, right-drag or `Space` + drag |

Snapping downloads `sam_base_sa1b` (about 700 MB on disk) on first use. Each image is encoded once in the background, which takes a while on a CPU; after that, each snap is quick. Segmentation models are checked as boxes.

### tune

Fine-tunes the detector on checked images and saves a new model, e.g. `models/dfine_small_coco_ft1/`. The original model stays unchanged.

| Argument | Long form | Description |
|---|---|---|
| `CHECK_FOLDER` | – | Folder from `check` |
| `-c` | `--confidence` | Confidence for the before/after check (default: 0.5) |
| – | `--epochs` | Training passes (default: 5) |
| – | `--lr` | Learning rate (default: 1e-5) |
| – | `--mix-coco` | COCO images mixed in so the other categories are kept (default: 50) |
| – | `--check-coco` | Extra COCO images for the before/after check (default: 20) |
| – | `--coco` | COCO dataset to take them from (default: `data/coco_subset`) |
| – | `--val-split` | Share of checked images held out (default: 0.2) |
| – | `--seed` | Split and shuffle seed (default: 0) |
| – | `--unfreeze-all` | Also train the backbone (slower, needs more data) |
| – | `--out` | Model folder (default: `models/<model>_ft<N>`) |

- **Training data:** only checked images are used, since unmarked objects would teach "background". With `-s`, only the checked categories are corrected.
- **Keeping what the model knows:** the backbone stays frozen and the learning rate is low by default.
- **Results:** before and after training, the counts are compared and saved in `tune_report.md`. The model's `entify.json` lists every image used, so benchmarks can leave them out.
- **Scope and speed:** works for D-FINE detectors. 29 checked and 35 COCO images × 5 epochs took 15 minutes on a CPU.

### Using your own model

`--model` takes:
- a KerasHub preset (e.g. `dfine_medium_coco`, `deeplab_v3_plus_resnet50_pascalvoc`)
- a preset folder saved with `model.save_to_preset(...)`
- a `.keras` file
- a SavedModel folder

Detectors return boxes. Segmenters return masks, and each connected region counts as one object.

Entify knows the category names of the D-FINE COCO presets and DeepLabV3 (Pascal VOC). For other models, pass `--labels FILE` or add a settings file: `entify.json` in the model folder, or `<name>.entify.json` next to a `.keras` file.

```json
{"labels": ["background", "lesion"], "input_size": [256, 256], "input_scale": 0.00392156862745098, "output": "logits"}
```

| Key | Meaning | Default |
|---|---|---|
| `labels` | Names in output order; `background` is never counted | – |
| `input_size` | Model input height and width | from the model |
| `input_scale` | Factor for 0–255 pixel values | `1` |
| `output` | `probabilities` or `logits` | `probabilities` |
| `channels` | `1` for grayscale | from the model |

Segmenters merge touching objects of one category into one region. Images are letterboxed to the model input. Tiling isn't available for segmenters.

## Classification

### collect

Serves a phone camera page for taking labelled photos, with the guide of the chosen [mask](#masks).
- **Snap** saves the whole frame to `<out>/<label>/<time>_<tags>.jpg`.
- **Choosing the label:** type it, pick it from the suggestions or the progress list, or press **Detect**. Detect lets a model fill it in once it is sure (above `--detect-confidence`) of the same label in 3 frames in a row.
- **No-object button** (e.g. **No card**): saves under the mask's empty label (e.g. `_no card`).
- **Undo** deletes the last photo.

| Argument | Long form | Description |
|---|---|---|
| – | `--host` | Address to serve on; use the PC's LAN address for a phone (default: `127.0.0.1`) |
| – | `--port` | Port (default: 1616) |
| – | `--out` | Photo folder (default: `data/classify/photos`) |
| – | `--labels` | CSV, one label per row (first column), for suggestions and progress |
| – | `--tags` | JSON of tag groups, e.g. `{"light": ["daylight", "lamp"]}`. At most one tag per group, letters and digits only; added to the file name |
| – | `--num-samples` | Photos wanted per label (default: 5) |
| – | `--mask` | `cards`, `people`, `animals`, `full` or a mask file (default: `cards`) |
| `-m` | `--model` | Model from [learn](#learn) for **Detect**; needs `--labels` |
| – | `--detect-confidence` | Probability needed to count as sure (default: 0.85) |
| – | `--cert`, `--key` | Own TLS certificate and key (PEM) instead of the self-signed one |

- **HTTPS:** phone browsers only allow the camera over HTTPS. A self-signed certificate is created in `data/classify/collect-cert/`; accept the warning once.
- **Firewall:** if the phone can't connect, allow the port in the firewall. The command is printed on start.
- **Saving:** photos are on disk before the page confirms them, so you can stop with Ctrl+C at any time.
- **Folder clashes:** labels that would share a folder are refused.

```bash
entify collect --host 192.168.0.10 --labels labels.csv --tags tags.json
entify collect --host 192.168.0.10 --mask animals --labels animals.csv -m models/classifier_2
```

### Masks

A mask defines one kind of object: the guide over the camera, and the crop the classifier gets (the guide's bounding box plus a margin, or the whole frame). `learn` stores the mask in the model, so `identify`, `test` and **Detect** crop exactly as in training.

| Mask | Guide | Margin | Input (H×W) | Empty label |
|---|---|---|---|---|
| `cards` | rounded 63:88 | 10 % | 448×320 | `_no card` |
| `people` | box 1:2 | 10 % | 448×224 | `_nobody` |
| `animals` | ellipse 4:3 | 15 % | 288×384 | `_no animal` |
| `full` | none, the whole frame | – | 320×320 | `_none` |

To add a mask, put a JSON file in [`src/entify/classification/masks/`](src/entify/classification/masks), or pass its path to `--mask`:

```json
{
  "description": "Playing and trading cards held flat in front of the camera",
  "overlay": {"shape": "rounded", "aspect": "63:88", "fill": 0.8, "radius": 0.04},
  "margin": 0.1,
  "size": "448x320",
  "nothing": "_no card",
  "split": " // ",
  "text": {"title": "Card photos", "label": "Card name", "nothing": "No card"}
}
```

- `overlay.shape`: `rect`, `rounded`, `ellipse` or `none`.
- `overlay.aspect`: width:height of the guide.
- `overlay.fill`: the largest share of the frame the guide takes.
- `overlay.radius`: corner radius of `rounded`, as a share of the guide's size.
- `margin`: share of the guide added on each side of the crop.
- `size`: default input for `learn`, in multiples of 32.
- `nothing`: the empty label.
- `split` (optional): `Fire // Ice` is saved in the folder `Fire`.
- `text`: page title, label placeholder and no-object button.

### learn

Trains a classifier with one class per CSV label, in CSV order, and saves it to `models/classifier_<N>/`. A label's images are in the subfolder named after it.
- Photos are cropped with the [mask](#masks). Images tagged `cropped` (`x_cropped.jpg`, `x_table-cropped.jpg`) are used as they are.
- Each step draws labels evenly, then an image of each, with new random effects.

| Argument | Long form | Description |
|---|---|---|
| – | `--labels` | Required: CSV, one label per row |
| – | `--training-data` | Required: one subfolder of images per label |
| – | `--in` | Required: a base model (new run) or a `checkpoint.pt` (continue a run), see below |
| – | `--mask` | Mask for a new run (default: `cards`) |
| – | `--test-data` | Test images laid out the same way; top-1/top-5 accuracy after each epoch and per label |
| – | `--skip-no-data` | Leave out labels without images instead of stopping |
| – | `--size` | Input HxW, multiples of 32 (default: the mask's) |
| – | `--batch` | Batch size (default: 128) |
| – | `--views` | Average uses of each image per epoch (default: 20) |
| – | `--head-epochs` | Epochs that train neck and class layer only (default: 4) |
| – | `--tune-epochs` | Epochs that also train the upper backbone (default: 12) |
| – | `--head-lr` / `--backbone-lr` | Learning rates (default: 0.003 / 0.0003) |
| – | `--seed` | Seed (default: 0) |
| – | `--device` | Torch device (default: GPU if available) |
| – | `--out` | Model folder (default: `models/classifier_<N>`, or the folder of a continued run) |

Effects (0 turns one off):

| Long form | Default | Description |
|---|---|---|
| `--flip` | off | Mirror half of the images (wrong for text and cards) |
| `--rotate` | 10 | Degrees either way |
| `--shift` | 0.05 | Share of the image size |
| `--scale` | 0.1 | Zoom in or out |
| `--perspective` | 0.05 | Corner movement, share of the image size |
| `--brightness` | 0.25 | Change up or down |
| `--contrast` | 0.25 | Change up or down |
| `--warmth` | 0.1 | Red up / blue down, or the reverse |
| `--blur` | 1.5 | Gaussian sigma in input pixels |
| `--noise` | 0.02 | Standard deviation, pixel values 0–1 |
| `--jpeg-compress` | 50 | Lowest JPEG quality (up to 100) |

`--in` takes either of these files:
- **A base model**, the pretrained network a new run starts from. Download it yourself, e.g. to `models/base/`. It must be an EfficientNet-Lite0, as one of:
  - the dhvazquez card model: `best.pt` of [dhvazquez/mtg_card_identification_embeddings](https://huggingface.co/dhvazquez/mtg_card_identification_embeddings) (MIT, the best start for `cards`)
  - a plain Lite0 state dict, such as timm's ImageNet `tf_efficientnet_lite0` (`.pt`, or `.safetensors` with the `safetensors` package); its embedding neck starts fresh
  - an earlier `model.pt`
- **A checkpoint**: the `checkpoint.pt` that `learn` saves in its output folder after every epoch.
  - Passing it continues that run with the run's own settings, mask and base. Other options are ignored with a warning, except `--device`.
  - Labels and images must be unchanged.
  - The file is deleted when the run finishes.

Training first starts the class layer from each label's mean embedding. Stage 1 then trains the neck and class layer, and stage 2 also the upper backbone. Labels without images stop the run unless you give `--skip-no-data`. Folders not in the CSV are ignored.

Output files:
- `model.onnx` (int8) and `model_fp32.onnx`
- `classes.json` with the labels, input format and mask
- `model.pt`
- `metrics.json` and `report.md`

```bash
entify learn --labels labels.csv --training-data data/classify/photos --test-data data/classify/test \
  --in models/base/dhvazquez_mtg/best.pt --mask cards --out models/classifier_1
entify learn --labels labels.csv --training-data data/classify/photos --test-data data/classify/test \
  --in models/classifier_1/checkpoint.pt   # continue after a stop
```

### identify

Prints the top labels and probabilities for an image or folder. Images are cropped with the model's mask unless they are tagged `cropped`.

| Argument | Long form | Description |
|---|---|---|
| `PATH` | – | Image file or folder |
| `-m` | `--model` | Model folder (default: newest `models/classifier_<N>`) |
| – | `--top` | Candidates shown (default: 5) |
| – | `--fp32` | Use the float model instead of int8 |

```bash
entify identify photos/ -m models/classifier_1 --top 3
```

### test

The [collect](#collect) camera page without the photo buttons. For the live frame, it shows each model's top 3 labels and time per frame, one column per model. Each model crops with its own mask, and the guide shown is the first model's. If you enter the label you are holding, right guesses turn green and a wrong first guess red.

| Argument | Long form | Description |
|---|---|---|
| `-m` | `--model` | Required, repeatable: model folder from [learn](#learn) |
| – | `--labels` | CSV of label suggestions (default: the models' labels) |
| – | `--fp32` | Use the float models |
| – | `--host`, `--port`, `--cert`, `--key` | As for [collect](#collect) |

```bash
entify test -m models/classifier_1 -m models/classifier_2 --host 192.168.0.10
```

## Development

### Test images

```bash
python scripts/fetch_coco_subset.py [--seed N]    # COCO val2017 subset with ground truth → data/coco_subset
python scripts/fetch_highres.py                   # fixed large Wikimedia photos → data/highres
python scripts/fetch_highres.py random [-q QUERY] [-n COUNT] [--min-width PX] [--seed N]  # → data/highres_random
```

The first COCO run downloads about 240 MB of annotations. Each folder gets a `SOURCES.md` with the author, licence and source of every image. Photos skipped because of Wikimedia rate limits are fetched on the next run.

### Benchmark

```bash
python benchmarks/run_benchmark.py [--seed N] [-t] [--sharpen [AMOUNT]] [--thresholds ...]
python benchmarks/compare_models.py -m dfine_small_coco -m models/dfine_small_coco_ft1 [--category person] [--images 200]
```

- `run_benchmark.py` compares counts with COCO ground truth and writes [`benchmark_results.md`](benchmarks/benchmark_results.md).
- `compare_models.py` compares models on one category, using 200 COCO images that none of them was trained or checked on; 50 of them don't contain the category.
  - It reports box precision, recall and F1 (IoU 0.5), counting error per threshold and AP50 in [`model_comparison.md`](benchmarks/model_comparison.md).
  - Without `-m`, it compares `dfine_small_coco` with every fine-tuned model.

## License

MIT, see [LICENSE](LICENSE).
