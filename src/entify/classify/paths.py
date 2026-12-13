from entify.storage import storage_dir

DATA_DIR = storage_dir("data")
MODEL_DIR = storage_dir("models")
CLASSIFY_DIR = DATA_DIR / "classify"
MODEL_PREFIX = "classifier_"
