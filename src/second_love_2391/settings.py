import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_SIZE = (224, 224)          # (height, width)
IMAGE_SHAPE = (*IMAGE_SIZE, 3)   # what the model's Input expects

HF_DATASET_URL = os.getenv('DATA_URL', "wargoninnovation/clothingdatasetsecondhand")
KAGGLE_DATA_DIR = Path("/kaggle/input/datasets/jarosawwlazo/second-love-2391/clothingdatasetsecondhand")
TRAIN_DIR = KAGGLE_DATA_DIR / "train"
TEST_DIR = KAGGLE_DATA_DIR / "test"
CLASS_NAMES = ['recycle', 'reuse']

BATCH_SIZE = 32
SEED = 42
VAL_TRAIN_SPLIT = 0.2
TEST_TRAIN_SPLIT = 0.2
