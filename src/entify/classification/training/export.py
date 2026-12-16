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

from .train import EVAL_BATCH, batches

OPSET = 17
CALIBRATION_IMAGES = 256
CALIBRATION_SEED = 4242
PARITY_IMAGES = 32
LATENCY_RUNS = 50
LATENCY_WARMUP = 5


class AugmentedCalibration(CalibrationDataReader):
    """Training images with effects, for the int8 quantization and the export check."""

    def __init__(self, augmenter, sampler):
        generator = torch.Generator(device=augmenter.device)
        generator.manual_seed(CALIBRATION_SEED)
        indices, _ = sampler.sample(CALIBRATION_IMAGES, generator)
        images = torch.cat([augmenter.get_augmented_images(batch, generator) for batch in batches(indices, EVAL_BATCH)])
        self.array = images.cpu().numpy()
        self.images = iter(self.array[:, None])

    def get_next(self):
        image = next(self.images, None)
        return None if image is None else {"image": image}


# int8 makes the model about 4x smaller and faster on CPU, e.g. on a phone or laptop.
def quantize_to_int8(fp32_path, int8_path, calibration):
    with tempfile.TemporaryDirectory(prefix="entify-quant-") as folder:
        prepared = Path(folder).joinpath("prepared.onnx")
        quant_pre_process(str(fp32_path), str(prepared))
        quantize_static(
            prepared, int8_path, calibration, quant_format=QuantFormat.QDQ, per_channel=True,
            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
        )


def get_onnx_session(path, threads=0):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def run_logits(session, images):
    return np.concatenate([session.run(None, {"image": image[None]})[0] for image in images])


def compute_export_check(model, paths, images):
    """Export correctness on calibration images (not an accuracy evaluation): the ONNX files against the PyTorch model."""
    fp32, int8 = get_onnx_session(paths["fp32"]), get_onnx_session(paths["int8"])
    sample = images[:PARITY_IMAGES]
    with torch.no_grad():
        reference = model(torch.from_numpy(sample)).numpy()
    fp32_logits = run_logits(fp32, images)
    return {
        "images": len(images),
        "fp32_max_logit_difference": float(np.abs(fp32_logits[:len(sample)] - reference).max()),
        "int8_top1_agreement": float((run_logits(int8, images).argmax(1) == fp32_logits.argmax(1)).mean()),
    }


def get_onnx_prediction_latency_ms(path, height, width):
    session = get_onnx_session(path, threads=1)
    image = np.random.default_rng(0).random((1, 3, height, width), dtype=np.float32)
    for _ in range(LATENCY_WARMUP):
        session.run(None, {"image": image})
    times = []
    for _ in range(LATENCY_RUNS):
        start = time.perf_counter()
        session.run(None, {"image": image})
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def get_model_description(labels, height, width, mask):
    return {
        "entify": __version__,
        "input": {"name": "image", "shape": [1, 3, height, width], "layout": "NCHW", "color": "RGB",
                  "range": [0, 1]},
        "output": {"name": "logits", "note": "one logit per class, in class_index order"},
        "classes": [{"class_index": index, "label": label} for index, label in enumerate(labels)],
        "mask": mask.to_dict(),
    }


def export_model(model, augmenter, sampler, labels, settings, mask, out_dir, fp32_file="model_fp32.onnx",
                 int8_file="model.onnx", weights_file="model.pt", classes_file="classes.json"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    height, width = settings.height, settings.width
    paths = {"fp32": out_dir.joinpath(fp32_file), "int8": out_dir.joinpath(int8_file)}
    # Changes the model in place, the saved weights and the export check below rely on it being float, CPU and eval.
    model = model.float().cpu().eval()
    torch.onnx.export(
        model, (torch.rand(1, 3, height, width),), str(paths["fp32"]), opset_version=OPSET, input_names=["image"],
        output_names=["logits"], dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False,
    )
    torch.save(model.state_dict(), out_dir.joinpath(weights_file))
    calibration = AugmentedCalibration(augmenter, sampler)
    quantize_to_int8(paths["fp32"], paths["int8"], calibration)
    out_dir.joinpath(classes_file).write_text(
        json.dumps(get_model_description(labels, height, width, mask), indent=1, ensure_ascii=False), encoding="utf-8")
    return paths, compute_export_check(model, paths, calibration.array)


def get_onnx_file_stats(paths, height, width):
    return {
        label: {
            "size_mb": path.stat().st_size / 2**20,
            "latency_ms": get_onnx_prediction_latency_ms(path, height, width),
        }
        for label, path in paths.items()
    }
