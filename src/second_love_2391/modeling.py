import tensorflow as tf
from tensorflow.keras import Sequential, Input, layers, metrics, optimizers
from tensorflow.keras import callbacks
from second_love_2391.preprocessing import *
from second_love_2391.settings import *
from datetime import datetime
from pathlib import Path
from tensorflow import keras


def compile_model(model, optimizer="adam", learning_rate=1e-3,
                  loss="binary_crossentropy", extra_metrics=None):
    if extra_metrics is None:
        extra_metrics = ["accuracy",
                         metrics.Precision(name="precision"),
                         metrics.Recall(name="recall"),
                         metrics.AUC(name="auc")]
    opt = optimizers.get({"class_name": optimizer,
                          "config": {"learning_rate": learning_rate}})
    model.compile(loss=loss, optimizer=opt, metrics=extra_metrics)
    return model


def initialize_model_a(image_size=IMAGE_SIZE):
    model = Sequential(name="model_A_template")
    model.add(Input(shape=image_size + (3,)))

    # First convolution + max pooling
    model.add(layers.Conv2D(8, (4, 4), padding="same", activation="relu"))
    model.add(layers.MaxPool2D(pool_size=(2, 2)))

    # Second convolution + max pooling
    model.add(layers.Conv2D(16, (3, 3), activation="relu"))
    model.add(layers.MaxPool2D(pool_size=(2, 2)))

    # Flatten + dense
    model.add(layers.Flatten())
    model.add(layers.Dense(10, activation="relu"))

    # Binary classification: 1 output = P(reuse)
    model.add(layers.Dense(1, activation="sigmoid"))
    return model

def train_model(model, X_train, y_train, X_val, y_val,
                epochs=50, patience=5, verbose=1):
    """Train with early stopping on val_loss; returns the Keras History."""
    es = callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                 restore_best_weights=True)
    return model.fit(X_train, y_train,
                     validation_data=(X_val, y_val),
                     epochs=epochs,          # early stopping usually stops sooner
                     callbacks=[es],
                     verbose=verbose)


MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def save_model(model, name=None):
    """Save a model to <project>/models/<name>.keras and return the path."""
    MODELS_DIR.mkdir(exist_ok=True)
    name = name or f"{model.name}_{datetime.now():%Y%m%d_%H%M%S}"
    path = MODELS_DIR / f"{name}.keras"
    model.save(path)
    return path


def load_model(name):
    """Load a model from <project>/models/. Accepts 'file.keras' or a full path."""
    path = Path(name)
    if not path.is_absolute():
        path = MODELS_DIR / path.name
    return keras.models.load_model(path)
