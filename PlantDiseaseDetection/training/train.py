"""Train a MobileNetV2 classifier using a PlantVillage-style dataset."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import tensorflow as tf
from tensorflow import keras

from preprocessing.augment import build_augmentation
from utils.helper import IMAGE_SIZE, MODEL_DIR

BEST_MODEL_PATH = MODEL_DIR / "mobilenet_model.keras"
LAST_MODEL_PATH = MODEL_DIR / "last_model.keras"


def load_datasets(dataset_dir: Path, batch_size: int, seed: int):
    train_dir = dataset_dir / "train"
    valid_dir = dataset_dir / "valid"
    if not valid_dir.exists():
        valid_dir = dataset_dir / "validation"
    if not train_dir.exists():
        raise FileNotFoundError(f"Training folder not found: {train_dir}")

    options = dict(image_size=IMAGE_SIZE, batch_size=batch_size, label_mode="int", seed=seed)
    if valid_dir.exists():
        train_ds = keras.utils.image_dataset_from_directory(train_dir, shuffle=True, **options)
        valid_ds = keras.utils.image_dataset_from_directory(valid_dir, shuffle=False, **options)
    else:
        train_ds = keras.utils.image_dataset_from_directory(train_dir, validation_split=0.2, subset="training", shuffle=True, **options)
        valid_ds = keras.utils.image_dataset_from_directory(train_dir, validation_split=0.2, subset="validation", shuffle=False, **options)
    if train_ds.class_names != valid_ds.class_names:
        raise ValueError("Training and validation folders must contain identical class names.")
    return train_ds, valid_ds, train_ds.class_names


def build_model(number_of_classes: int, learning_rate: float) -> keras.Model:
    base = keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=(*IMAGE_SIZE, 3))
    base.trainable = False
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3))
    x = build_augmentation()(inputs)
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.25)(x)
    outputs = keras.layers.Dense(number_of_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="plant_disease_mobilenetv2")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def load_or_build_model(number_of_classes: int, learning_rate: float, resume: bool) -> keras.Model:
    """Load the latest checkpoint when resuming, otherwise create a new model."""
    if not resume:
        return build_model(number_of_classes, learning_rate)

    checkpoint_path = LAST_MODEL_PATH if LAST_MODEL_PATH.exists() else BEST_MODEL_PATH
    if not checkpoint_path.exists():
        raise FileNotFoundError("No saved model found to resume. Train without --resume first.")
    model = keras.models.load_model(checkpoint_path)
    if model.output_shape[-1] != number_of_classes:
        raise ValueError("The saved model's number of classes does not match the current dataset.")
    print(f"Resuming from: {checkpoint_path}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=PROJECT_ROOT / "dataset")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Resume from last_model.keras, or the best saved model if no latest checkpoint exists.")
    parser.add_argument("--initial-epoch", type=int, default=0, help="Completed epoch count when resuming; 13 starts at epoch 14.")
    parser.add_argument("--patience", type=int, default=4, help="Early-stopping patience; use 0 to train all requested epochs.")
    args = parser.parse_args()

    if not 0 <= args.initial_epoch < args.epochs:
        parser.error("--initial-epoch must be at least 0 and lower than --epochs.")
    if args.patience < 0:
        parser.error("--patience must be 0 or greater.")

    tf.keras.utils.set_random_seed(args.seed)
    train_ds, valid_ds, class_names = load_datasets(args.dataset, args.batch_size, args.seed)
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune)
    valid_ds = valid_ds.prefetch(autotune)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model = load_or_build_model(len(class_names), args.learning_rate, args.resume)
    callbacks = [
        keras.callbacks.ModelCheckpoint(BEST_MODEL_PATH, monitor="val_accuracy", save_best_only=True),
        keras.callbacks.ModelCheckpoint(LAST_MODEL_PATH, save_best_only=False),
    ]
    if args.patience:
        callbacks.insert(0, keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=args.patience, restore_best_weights=True))

    model.fit(train_ds, validation_data=valid_ds, initial_epoch=args.initial_epoch, epochs=args.epochs, callbacks=callbacks)
    with (MODEL_DIR / "class_names.json").open("w", encoding="utf-8") as file:
        json.dump(class_names, file, indent=2)
    print(f"Best model saved to: {BEST_MODEL_PATH}")
    print(f"Latest checkpoint saved to: {LAST_MODEL_PATH}")
    print(f"Classes saved to: {MODEL_DIR / 'class_names.json'}")


if __name__ == "__main__":
    main()