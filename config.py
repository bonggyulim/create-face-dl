from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
GENERATOR_CHECKPOINT = ROOT_DIR / "epoch_0073.pt"
CLASSIFIER_CHECKPOINT = ROOT_DIR / "attr_classifier_attr_classifier_20260408.pt"

CONDITION_ATTRS = [
    "Male",
    "Eyeglasses",
    "Young",
    "Black_Hair",
    "Blond_Hair",
    "Brown_Hair",
]

Z_DIM = 100
COND_DIM = len(CONDITION_ATTRS)
IMAGE_SIZE = 64
IMAGE_CHANNELS = 3
FC_FEATURES = 512 * 4 * 4

