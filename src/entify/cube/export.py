import json
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from entify import __version__
from entify.cube.augment import CardRenderer
from entify.cube.train import FaceSampler, batches, pick_device

OPSET = 17
CALIBRATION_IMAGES = 256
CALIBRATION_SEED = 4242
PARITY_IMAGES = 32
LATENCY_RUNS = 50
LATENCY_WARMUP = 5
FP32_FILE = "model_fp32.onnx"
INT8_FILE = "model.onnx"


def next_model_dir(models_dir):
    numbers = [int(path.name.split("_")[1]) for path in Path(models_dir).glob("cube_*")
               if path.name.split("_")[1].isdigit()]
    return Path(models_dir) / f"cube_{max(numbers, default=0) + 1}"


def export_onnx(model, path, height, width):
    model = model.float().cpu().eval()
    example = torch.rand(1, 3, height, width)
    torch.onnx.export(
        model, (example,), str(path), opset_version=OPSET, input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False,
    )


class RenderedCalibration(CalibrationDataReader):
    def __init__(self, cards, height, width, device):
        device = pick_device(device)
        renderer = CardRenderer(cards.image_paths, height, width, device)
        sampler = FaceSampler(cards.face_classes, device)
        generator = torch.Generator(device=device)
        generator.manual_seed(CALIBRATION_SEED)
        faces, _ = sampler.sample(CALIBRATION_IMAGES, generator)
        images = torch.cat([renderer.render(batch, generator) for batch in batches(faces, 64)])
        self.array = images.cpu().numpy()
        self.images = iter(self.array[:, None])

    def get_next(self):
        image = next(self.images, None)
        return None if image is None else {"image": image}


def quantize(fp32_path, int8_path, calibration):
    with tempfile.TemporaryDirectory(prefix="entify-quant-") as folder:
        prepared = Path(folder) / "prepared.onnx"
        quant_pre_process(str(fp32_path), str(prepared))
        quantize_static(
            prepared, int8_path, calibration, quant_format=QuantFormat.QDQ, per_channel=True,
            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
        )


def onnx_session(path, threads=0):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def run_logits(session, images):
    return np.concatenate([session.run(None, {"image": image[None]})[0] for image in images])


def parity(model, paths, images):
    """Export correctness on rendered views (not an accuracy evaluation): the ONNX files against the PyTorch model."""
    fp32, int8 = onnx_session(paths["fp32"]), onnx_session(paths["int8"])
    sample = images[:PARITY_IMAGES]
    with torch.no_grad():
        reference = model(torch.from_numpy(sample)).numpy()
    fp32_logits = run_logits(fp32, images)
    return {
        "images": len(images),
        "fp32_max_logit_difference": float(np.abs(fp32_logits[:len(sample)] - reference).max()),
        "int8_top1_agreement": float((run_logits(int8, images).argmax(1) == fp32_logits.argmax(1)).mean()),
    }


def latency_ms(path, height, width):
    session = onnx_session(path, threads=1)
    image = np.random.default_rng(0).random((1, 3, height, width), dtype=np.float32)
    for _ in range(LATENCY_WARMUP):
        session.run(None, {"image": image})
    times = []
    for _ in range(LATENCY_RUNS):
        start = time.perf_counter()
        session.run(None, {"image": image})
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def classes_json(cards, height, width):
    return {
        "entify": __version__,
        "input": {"name": "image", "shape": [1, 3, height, width], "layout": "NCHW", "color": "RGB",
                  "range": [0, 1]},
        "output": {
            "name": "logits",
            "note": "one logit per class, in class_index order; to restrict to the cards in a cube, set the logits "
                    "of all other classes to -inf (or drop them) before the softmax, never to 0",
        },
        "pool_source": cards.pool["source"],
        "classes": [
            {"class_index": card["class_index"], "scryfall_id": card["scryfall_id"], "oracle_id": card["oracle_id"],
             "name": card["name"], "lang": cards.manifest[str(card["class_index"])]["lang"]}
            for card in cards.pool["cards"]
        ],
    }


def export_model(model, cards, settings, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    height, width = settings.height, settings.width
    paths = {"fp32": out_dir / FP32_FILE, "int8": out_dir / INT8_FILE}
    export_onnx(model, paths["fp32"], height, width)
    torch.save(model.state_dict(), out_dir / "model.pt")
    calibration = RenderedCalibration(cards, height, width, settings.device)
    quantize(paths["fp32"], paths["int8"], calibration)
    write_classes(cards, height, width, out_dir)
    (out_dir / "pool.json").write_text(json.dumps(cards.pool, indent=1, ensure_ascii=False), encoding="utf-8")
    return paths, parity(model, paths, calibration.array)


def write_classes(cards, height, width, out_dir):
    (Path(out_dir) / "classes.json").write_text(
        json.dumps(classes_json(cards, height, width), indent=1, ensure_ascii=False), encoding="utf-8"
    )


def measure_files(paths, height, width):
    return {
        label: {"size_mb": path.stat().st_size / 2**20, "latency_ms": latency_ms(path, height, width)}
        for label, path in paths.items()
    }

