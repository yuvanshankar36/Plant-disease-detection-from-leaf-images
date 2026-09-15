"""Load the trained model and predict a class for one image."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from tensorflow import keras

from preprocessing.resize import prepare_image, validate_image
from utils.helper import MODEL_DIR

MODEL_PATH = MODEL_DIR / "mobilenet_model.keras"
LABELS_PATH = MODEL_DIR / "class_names.json"


@lru_cache(maxsize=1)
def load_artifacts() -> tuple[keras.Model, list[str]]:
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        raise FileNotFoundError("No trained model found. Run: python training/train.py")
    with LABELS_PATH.open(encoding="utf-8") as file:
        labels = json.load(file)
    return keras.models.load_model(MODEL_PATH), labels


def predict_uploaded_file(file_name: str, content: bytes) -> dict[str, object]:
    image = validate_image(file_name, content)
    model, labels = load_artifacts()
    probabilities = model.predict(prepare_image(image), verbose=0)[0]
    index = int(np.argmax(probabilities))
    return {
        "label": labels[index],
        "confidence": float(probabilities[index]),
        "image": image,
        "top_predictions": [
            {"label": labels[i], "confidence": float(probabilities[i])}
            for i in np.argsort(probabilities)[::-1][:3]
        ],
    }
