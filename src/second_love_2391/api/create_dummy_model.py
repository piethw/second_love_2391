"""
Create an untrained dummy model to test the API.

Why this exists:
    The real model is trained by the rest of the team. To build and test the API
    in the meantime, we need a model file with the same "plug shape" as the real
    one. This script creates such a placeholder.

Important:
    The predictions of this model are random and meaningless, because the model
    has never been trained. Its only purpose is to check that the whole chain
    works: upload -> preprocessing -> model -> response.
    Replace the saved file with the real trained model once it is available.

The contract between the API and the model (agreed in the team):
    - Input:  an RGB image batch of any size, shape (1, height, width, 3),
              with pixel values from 0 to 255.
    - The model does the Resizing and Rescaling itself (first layers), so the API
      does not have to know how the model was trained.
    - Output: one value between 0 and 1 = probability of class 1 (reuse).
              A value close to 0 means class 0 (recycle).

Usage (from the project root):
    uv run python src/second_love_2391/api/create_dummy_model.py
"""

from pathlib import Path

from tensorflow import keras
from tensorflow.keras import layers

# Placeholder: has to match the image size used for training the real model.
# Only change this number here, it is used by the Resizing layer below.
IMG_SIZE = (224, 224)

# Where the model is saved. This file lives in src/second_love_2391/api/, so the
# project root is 3 levels above it: api -> second_love_2391 -> src -> project root.
MODELS_DIR = Path(__file__).resolve().parents[3] / "models"
MODEL_PATH = MODELS_DIR / "dummy_model.keras"


def build_dummy_model() -> keras.Model:
    """
    Build a small, untrained CNN that follows the API/model contract.

    The model has three parts:
        1. Preprocessing layers (Resizing, Rescaling). They are part of the model,
           so training and prediction always use exactly the same preprocessing.
        2. A minimal convolutional part, just enough to have something to predict
           with. The real model will have a better architecture here.
        3. An output layer with one sigmoid neuron for the binary decision
           recycle (0) versus reuse (1).

    Returns:
        An untrained Keras model. Its weights are random.
    """
    model = keras.Sequential(
        [
            # Input: images of any height and width, with 3 color channels (RGB).
            # "None" means the size is not fixed, so the API can send the original size.
            layers.Input(shape=(None, None, 3)),
            # Preprocessing 1: resize every image to the size the model works with.
            layers.Resizing(*IMG_SIZE),
            # Preprocessing 2: scale pixel values from 0-255 down to 0-1.
            layers.Rescaling(1.0 / 255),
            # Convolution: 4 filters with 3x3 kernels look for simple patterns.
            # A real model would use more filters and more layers.
            layers.Conv2D(4, kernel_size=3, activation="relu"),
            # Average each of the 4 feature maps to a single number, so we get a
            # short vector. This replaces Flatten and keeps the model small.
            layers.GlobalAveragePooling2D(),
            # Output: 1 neuron with sigmoid = probability of class 1 (reuse).
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    return model


def main() -> None:
    """
    Build the dummy model and save it to the models folder.

    The file contains the architecture (including the preprocessing layers) and
    the random weights. The API loads this file with keras.models.load_model().
    """
    model = build_dummy_model()

    # Create the models folder if it does not exist yet (no error if it does).
    MODELS_DIR.mkdir(exist_ok=True)

    model.save(MODEL_PATH)
    print(f"Dummy model saved to {MODEL_PATH}")


# Run main() only when the file is executed directly, not when it is imported.
if __name__ == "__main__":
    main()
