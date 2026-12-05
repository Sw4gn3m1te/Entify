from entify.storage import storage_dir

DATA_DIR = storage_dir("data")
MODEL_DIR = storage_dir("models")
CUBE_DIR = DATA_DIR / "cube"
SCRYFALL_DIR = DATA_DIR / "scryfall"
IMAGE_DIR = CUBE_DIR / "images"
POOL_FILE = CUBE_DIR / "pool.json"
BASE_CHECKPOINT = MODEL_DIR / "base" / "dhvazquez_mtg" / "best.pt"
