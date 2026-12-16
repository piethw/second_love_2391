"""
Second Love API.

Receives an image of a garment, prepares it and asks the CNN model whether the
garment should be reused or recycled.

The API only decodes the upload and fixes its rotation. Resizing, normalisation and
the batch dimension are done by `preprocess_single_image` from the package
(second_love_2391.preprocessing), so the API uses the same preprocessing as the
training code.

"""

import io
import json

import numpy as np

from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from tensorflow import keras
from second_love_2391.preprocessing import preprocess_single_image
import joblib
from second_love_2391.tabular.answers import NOT_SURE
from second_love_2391.tabular.answers_model import MODEL_PATH as ANSWERS_MODEL_PATH, predict_answers
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from fastapi import Response
from second_love_2391.cutout import CutoutError, cut_out




# Image formats we accept. Everything else (e.g. PDF) is rejected with a clear error.
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}

# Location of the model file. This file lives in api/, so the project root is
# 1 level above it: api -> project root.
# Trained model (B model, from the Kaggle notebook). It contains its own Rescaling layer,
# so the API only sends resized images with values 0-255.

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "effnet_b0_export_excluded.keras"






# The model returns the probability of class 1. Class names: 0 = recycle, 1 = reuse.
CLASS_NAMES = {0: "recycle", 1: "reuse"}

# The final result is decided on the combined score of the photo and the answers.
# A score of DECISION_THRESHOLD or higher means "reuse". Change only these two numbers to tune it.
PHOTO_WEIGHT = 0.5          # the answers get 1 - PHOTO_WEIGHT
DECISION_THRESHOLD = 0.6


# Gatekeeper model: is the photo a single garment? Class 1 = clothing.
GATE_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "clothes_gate.keras"
GATE_THRESHOLD = 0.5   # probability_clothing >= 0.5 -> accepted. Change only this number to tune it.

## Garment type model: which of 5 categories is it (EfficientNetB1, input 240x240, pixel values 0-255).
GARMENT_TYPE_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "effnetb1_garment_type_classifier.keras"
GARMENT_TYPE_CLASSES_PATH = Path(__file__).resolve().parents[1] / "models" / "classes.json"
GARMENT_TYPE_SIZE = 240
GARMENT_TYPE_MIN_CONFIDENCE = 0.8   # below this the website shows nothing. Change only this number to tune it.

# Allowed answers for the 3 optional questions (the website sends exactly these values).
# FastAPI rejects any other value automatically with error 422.
Condition = Literal["good", "fair", "poor", "not_sure"]
Pilling = Literal["none", "a_little", "a_lot", "not_sure"]
Stains = Literal["none", "minor", "major", "not_sure"]


app = FastAPI(
    title="Second Love API",
    description="Predicts whether a garment should be reused (1) or recycled (0).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://secondlove.clothes-check.workers.dev",
        "http://localhost:5500",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the model once when the API starts, not on every request (loading is slow).
model = keras.models.load_model(MODEL_PATH)
# Load the answers model (3 questions) once at startup.
# If the file is missing, the API still works with the CNN only.
answers_model = joblib.load(ANSWERS_MODEL_PATH) if ANSWERS_MODEL_PATH.exists() else None

# Load the gatekeeper once at startup. If the file is missing, /gate accepts every photo.
gate_model = keras.models.load_model(GATE_MODEL_PATH) if GATE_MODEL_PATH.exists() else None

# Load the garment type model once at startup. If a file is missing, /garment_type answers "not checked".
garment_type_model = None
garment_type_classes = None
if GARMENT_TYPE_MODEL_PATH.exists() and GARMENT_TYPE_CLASSES_PATH.exists():
    garment_type_model = keras.models.load_model(GARMENT_TYPE_MODEL_PATH)
    garment_type_classes = json.loads(GARMENT_TYPE_CLASSES_PATH.read_text())

def decode_image(image_bytes: bytes) -> Image.Image:
    """
    Turn the raw bytes of an uploaded file into an upright RGB image.

    Steps:
        1. Decode the bytes into an image (fails for corrupt or non-image files).
        2. Correct the rotation using the EXIF orientation tag (phone photos).
        3. Convert to RGB, so the image always has exactly 3 color channels.

        Resizing and normalisation are NOT done here, see `preprocess_single_image`.

    Args:
        image_bytes: The raw content of the uploaded file.

    Returns:
        A PIL image in RGB mode, in its original size.

    Raises:
        HTTPException: 400 if the bytes cannot be read as an image.

    Known limitations:
        The rotation correction only reads the EXIF "Orientation" tag in the file
        metadata. It does not look at what is in the picture. If the tag is 1 (normal)
        or missing, the image is left unchanged. This is the case for screenshots,
        downloaded images and most PNG or WebP files. So an image that is lying on
        its side but has no EXIF tag will NOT be corrected. Detecting that would need
        its own model, which is out of scope. Data augmentation (random rotations
        during training) helps the model to cope with slightly rotated images.
    """
    try:
        # 1. Decode the bytes into an image
        image = Image.open(io.BytesIO(image_bytes))

        # 2. Rotate according to the EXIF orientation tag (does nothing if there is none)
        image = ImageOps.exif_transpose(image)

        # 3. Make sure there are exactly 3 color channels (handles RGBA, grayscale, ...)
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(
            status_code=400,
            detail="The file could not be read as an image. Please upload a valid JPEG, PNG or WebP.",
        ) from error

async def read_upload_image(file: UploadFile) -> Image.Image:
    """Check the file type and decode the upload into an upright RGB image."""
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Please upload a JPEG, PNG or WebP image.",
        )
    return decode_image(await file.read())


@app.get("/")
def root():
    """Health check: returns a simple status to show that the API is running."""
    return {"status": "ok"}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    condition: Optional[Condition] = Form(None),
    pilling: Optional[Pilling] = Form(None),
    stains: Optional[Stains] = Form(None),
):
    """
    Receive an uploaded image and predict whether it should be reused or recycled.

    Args:
        file: The uploaded image (JPEG, PNG or WebP).
        condition: Optional overall condition (good, fair, poor, not_sure).
        pilling: Optional pilling level (none, a_little, a_lot, not_sure).
        stains: Optional stains level (none, minor, major, not_sure).

    Returns:
        The filename, the final label ("reuse" or "recycle") and the combined score.
        The label is decided on the score: the photo and the answers count 50/50
        (only the photo if no question was answered), and DECISION_THRESHOLD or
        higher means reuse. The probability of the photo model and the one of the
        answers model are returned too.

    Raises:
        HTTPException: 415 if the file type is not allowed,
            400 if the file cannot be read as an image.
    """
    # Check the file type announced by the client
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Please upload a JPEG, PNG or WebP image.",
        )

    # Read the raw bytes, decode them and fix the rotation
    image_bytes = await file.read()
    image = decode_image(image_bytes)

    # Resize, normalise and add the batch dimension: shape (1, 224, 224, 3)
    image_array = preprocess_single_image(image)

    # Ask the model: it returns one value per image, the probability of class 1 (reuse)
    probability_reuse = float(model.predict(image_array, verbose=0)[0][0])

    # True if the user answered at least one question
    answered = any(a is not None for a in (condition, pilling, stains))

    # Result from the 3 answers. Skipped questions count as "not_sure".
    # It stays None if no question was answered or the model file is missing.
    answers_probability_reuse = None
    if answered and answers_model is not None:
        result = predict_answers(
            answers_model,
            condition or NOT_SURE,
            pilling or NOT_SURE,
            stains or NOT_SURE,
        )
        answers_probability_reuse = result["probability_reuse"]

    # True only if the answers were really taken into account
    answers_used = answers_probability_reuse is not None

    # Combine the photo and the answers. Without answers, only the photo counts.
    if answers_used:
        score = PHOTO_WEIGHT * probability_reuse + (1 - PHOTO_WEIGHT) * answers_probability_reuse
    else:
        score = probability_reuse
    label = CLASS_NAMES[1] if score >= DECISION_THRESHOLD else CLASS_NAMES[0]

    return {
        "filename": file.filename,
        "label": label,                                    # final result, decided on the combined score
        "score": round(score, 4),                          # combined score between 0 and 1
        "probability_reuse": round(probability_reuse, 4),  # photo model alone
        "answers_used": answers_used,
        "answers_probability_reuse": answers_probability_reuse,   # answers model alone
    }



@app.post("/gate")
async def gate(file: UploadFile = File(...)):
    """
    Check if the photo shows a garment, before the user spends time on the next steps.

    Returns:
        is_clothing: True if the photo is accepted.
        probability_clothing: the model score between 0 and 1 (None if no gatekeeper is loaded).
        checked: False if no gatekeeper is loaded, the photo is then accepted without a check.
    """
    image = await read_upload_image(file)
    if gate_model is None:
        return {"is_clothing": True, "probability_clothing": None, "checked": False}

    image_array = preprocess_single_image(image)   # same resize as the training notebook
    probability = float(gate_model.predict(image_array, verbose=0)[0][0])
    return {
        "is_clothing": probability >= GATE_THRESHOLD,
        "probability_clothing": round(probability, 4),
        "checked": True,
    }


@app.post("/garment_type")
async def garment_type(file: UploadFile = File(...)):
    """
        Say which type of garment the photo shows (one of 5 categories).


    Returns:
        garment_type: the best type, or None if the model is less than GARMENT_TYPE_MIN_CONFIDENCE sure.
        confidence: the score of the best type between 0 and 1 (None if no model is loaded).
        types: all type names the model knows (the website offers them if the guess is not right).
        checked: False if the model is not loaded.
    """
    image = await read_upload_image(file)
    if garment_type_model is None:
        return {"garment_type": None, "confidence": None, "types": [], "checked": False}

    # Cut the garment out first (the model learned from cut-out garments). No garment found: use the original photo.
    try:
        prepared = await run_in_threadpool(cut_out, image, crop=True)
    except CutoutError:
        prepared = image

    prepared = prepared.convert("RGB").resize((GARMENT_TYPE_SIZE, GARMENT_TYPE_SIZE))
    x = np.asarray(prepared, dtype="float32")[None]     # shape (1, 240, 240, 3), values 0-255
    probabilities = garment_type_model.predict(x, verbose=0)[0]
    best = int(np.argmax(probabilities))
    confidence = float(probabilities[best])
    return {
        "garment_type": garment_type_classes[best] if confidence >= GARMENT_TYPE_MIN_CONFIDENCE else None,
        "confidence": round(confidence, 4),
        "types": garment_type_classes,
        "checked": True,
    }

@app.post("/cutout")
async def cutout(
    file: UploadFile = File(...),
    crop: bool = Form(True),
    transparent: bool = Form(False),
):
    """
    Cut the garment out of the photo (the garment is found automatically).

    Args:
        file: The uploaded photo (JPEG, PNG or WebP).
        crop: True (default) = the final image: the garment on a black background, cut to
            the garment and square (the models were trained with black backgrounds).
            False = a preview in the same frame as the photo.
        transparent: Only for the preview (crop=False). True = the background is see-through
            (PNG with an alpha channel, the page shows a checkerboard behind it), False (default) = black.

    Returns:
        A PNG image.

    Raises:
        HTTPException: 415 if the file type is not allowed, 400 if the photo cannot be read,
            422 if no garment was found.
    """
    image = await read_upload_image(file)
    try:
        # GrabCut takes a moment: run it in a worker thread, so the API can answer other requests meanwhile
        result = await run_in_threadpool(cut_out, image, crop=crop, transparent=transparent)
    except CutoutError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    buffer = io.BytesIO()
    result.save(buffer, format="PNG")
    return Response(content=buffer.getvalue(), media_type="image/png")
