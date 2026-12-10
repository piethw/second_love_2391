"""Plots for training history and model results."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay


def plot_history(history, metrics=None):
    """
    Plot training vs. validation curves for the loss and each metric.

    Args:
        history: the History object returned by model.fit (or train_model).
        metrics (list, optional): which metrics to plot, e.g. ["loss", "auc"].
            Defaults to all metrics recorded during training.
    """
    hist = history.history
    if metrics is None:
        metrics = [k for k in hist if not k.startswith("val_")]

    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 3.5))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, metrics):
        ax.plot(hist[m], label="train")
        if f"val_{m}" in hist:
            ax.plot(hist[f"val_{m}"], label="validation")
        ax.set_title(m)
        ax.set_xlabel("epoch")
        ax.legend()
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(model, X, y, threshold=0.5,
                          labels=("recycle", "reuse")):
    """
    Show the confusion matrix of a binary classifier on (X, y).

    Args:
        model: a trained Keras model with one sigmoid output.
        X, y: the data to evaluate on (e.g. X_val, y_val).
        threshold (float): probability above which a prediction counts as 'reuse'.
        labels (tuple): names for class 0 and class 1.
    """
    y_pred = (model.predict(X, verbose=0).ravel() >= threshold).astype(int)
    ConfusionMatrixDisplay.from_predictions(np.asarray(y).astype(int), y_pred,
                                            display_labels=labels,
                                            cmap="Blues")
    plt.title("Confusion matrix")
    plt.show()
