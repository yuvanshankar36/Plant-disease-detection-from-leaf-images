"""Image validation and consistent MobileNetV2 preprocessing."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from utils.helper import ALLOWED_EXTENSIONS, IMAGE_SIZE


def validate_image(file_name: str, content: bytes, max_size_mb: int = 10) -> Image.Image:
    """Validate an uploaded JPEG/PNG and return a safe RGB PIL image."""
    suffix = Path(file_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Upload a JPG, JPEG, or PNG image.")
    if not content:
        raise ValueError("The uploaded file is empty.")
    if len(content) > max_size_mb * 1024 * 1024:
        raise ValueError(f"Image must be smaller than {max_size_mb} MB.")
    try:
        with Image.open(io.BytesIO(content)) as source:
            source.verify()
        with Image.open(io.BytesIO(content)) as source:
            return source.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError("The file is corrupted or is not a valid image.") from exc


def prepare_image(image: Image.Image) -> np.ndarray:
    """Resize, convert RGB, and apply the preprocessing used by MobileNetV2."""
    resized = image.resize(IMAGE_SIZE)
    pixels = np.asarray(resized, dtype=np.float32)
    return np.expand_dims(preprocess_input(pixels), axis=0)
