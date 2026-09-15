"""Training-time augmentation layer."""
from tensorflow import keras


def build_augmentation() -> keras.Sequential:
    return keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal"),
            keras.layers.RandomRotation(0.12),
            keras.layers.RandomZoom(0.12),
            keras.layers.RandomContrast(0.15),
            keras.layers.RandomTranslation(0.08, 0.08),
        ],
        name="augmentation",
    )
