"""Shared paths and display helpers."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "model"
DATABASE_PATH = PROJECT_ROOT / "database" / "disease.db"
IMAGE_SIZE = (224, 224)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def display_name(label: str) -> str:
    """Turn PlantVillage's `Tomato___Early_blight` into readable text."""
    return label.replace("___", " — ").replace("_", " ").strip()


def label_parts(label: str) -> tuple[str, str]:
    values = label.split("___", maxsplit=1)
    plant = values[0].replace("_", " ")
    condition = (values[1] if len(values) == 2 else "Unknown").replace("_", " ")
    return plant, condition

