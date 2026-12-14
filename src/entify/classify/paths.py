from entify.storage import DATA_DIR, MODELS_DIR, folder_number, get_next_numbered_dir

CLASSIFY_DIR = DATA_DIR / "classify"
MODEL_PREFIX = "classifier_"

# The files of a model folder from entify learn.
INT8_FILE = "model.onnx"
FP32_FILE = "model_fp32.onnx"
WEIGHTS_FILE = "model.pt"
CLASSES_FILE = "classes.json"
METRICS_FILE = "metrics.json"
REPORT_FILE = "report.md"
CHECKPOINT_FILE = "checkpoint.pt"


def model_number(path):
    return folder_number(path, MODEL_PREFIX)


def get_next_model_dir(models_dir=MODELS_DIR):
    return get_next_numbered_dir(models_dir, MODEL_PREFIX)

