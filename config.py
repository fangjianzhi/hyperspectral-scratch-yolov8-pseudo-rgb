from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_DIR.parent

TRAIN_NPY_DIR = DATA_ROOT / "train"
VAL_NPY_DIR = DATA_ROOT / "val"
TRAIN_JSON_DIR = DATA_ROOT / "train_json"
VAL_JSON_DIR = DATA_ROOT / "val_json"
TRAIN_MASK_DIR = DATA_ROOT / "train_mask"
VAL_MASK_DIR = DATA_ROOT / "val_mask"

YOLO_DATASET_DIR = PROJECT_DIR / "dataset"
DATA_YAML_PATH = YOLO_DATASET_DIR / "dataset.yaml"
BAND_SELECTION_PATH = PROJECT_DIR / "band_selection.json"

CLASS_NAMES = ["scratch"]
NC = len(CLASS_NAMES)

# YOLOv8 is an RGB model, so hyperspectral data is projected to 3 channels.
# "auto" ranks bands by train-mask foreground/background separability.
BAND_MODE = "auto"
MANUAL_BANDS = [60, 180, 330]
NUM_OUTPUT_BANDS = 3
MIN_BAND_GAP = 12
SAMPLES_PER_IMAGE = 6000

# Full scenes are 1010 x 1600. Overlapping 512 px tiles keep scratches large
# enough for detection while still fitting common GPUs comfortably.
PATCH_SIZE = 512
OVERLAP = 0.5
KEEP_EMPTY_RATIO = 1.0
MIN_BOX_SIZE = 3.0
MIN_POLYGON_AREA = 8.0

IMAGE_EXT = ".png"
RANDOM_SEED = 42

DEFAULT_MODEL_CANDIDATES = [
    DATA_ROOT.parent / "pythonProject" / "pythonProject" / "yolov8s.pt",
    DATA_ROOT.parent / "pythonProject" / "pythonProject" / "yolov8n.pt",
    Path("yolov8s.pt"),
    Path("yolov8n.pt"),
]

TRAIN_EPOCHS = 100
TRAIN_IMGSZ = PATCH_SIZE
TRAIN_BATCH = 8
TRAIN_DEVICE = "0"
TRAIN_WORKERS = 0

