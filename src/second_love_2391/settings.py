import os
from pathlib import Path


IMAGE_SIZE = (224, 224)          # (height, width)
IMAGE_SHAPE = (*IMAGE_SIZE, 3)   # what the model's Input expects

HF_DATASET_URL = os.getenv('DATA_URL', "wargoninnovation/clothingdatasetsecondhand")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
