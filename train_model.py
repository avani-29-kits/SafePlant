
import json
import os
from pathlib import Path

import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "safeplant_model.keras"
CLASS_PATH = MODEL_DIR / "class_names.json"

DATASET_FOLDER = "Plant_leave_diseases_dataset_without_augmentation"
IMAGE_SIZE = (160, 160)
BATCH_SIZE = 16
SEED = 42

INITIAL_EPOCHS = 8
FINE_TUNE_EPOCHS = 3

MODEL_DIR.mkdir(parents=True, exist_ok=True)
tf.keras.utils.set_random_seed(SEED)


def find_dataset():
    custom_path = os.environ.get("SAFEPLANT_DATASET_DIR")

    if custom_path:
        path = Path(custom_path)
        if path.is_dir():
            return path

    base = Path.home() / "tensorflow_datasets" / "downloads" / "extracted"

    matches = list(base.glob(f"ZIP*/{DATASET_FOLDER}"))

    if not matches:
        raise FileNotFoundError("Extracted PlantVillage dataset not found.")

    return matches[0]


print("\nFinding extracted PlantVillage dataset...")
DATASET_DIR = find_dataset()
print("Dataset:", DATASET_DIR)

print("\nLoading training images...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.20,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.20,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True
)

class_names = train_ds.class_names
num_classes = len(class_names)

CLASS_PATH.write_text(
    json.dumps(class_names, indent=4),
    encoding="utf-8"
)

print("Classes:", num_classes)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)


print("\nBuilding MobileNetV2...")

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10),
], name="augmentation")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = tf.keras.Input(shape=(160, 160, 3))

x = augmentation(inputs)

# Matches the RGB 0-255 input from app.py.
x = tf.keras.layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1
)(x)

x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.30)(x)
x = tf.keras.layers.Dense(256, activation="relu")(x)
x = tf.keras.layers.Dropout(0.20)(x)

outputs = tf.keras.layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


print("\nStarting initial training...")

initial_callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        restore_best_weights=True
    )
]

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=INITIAL_EPOCHS,
    callbacks=initial_callbacks
)

print("\nSaving initial model...")
model.save(MODEL_PATH)


print("\nStarting fine-tuning...")

base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

fine_callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=2,
        restore_best_weights=True
    )
]

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=FINE_TUNE_EPOCHS,
    callbacks=fine_callbacks
)

print("\nSaving final model...")
model.save(MODEL_PATH)

print("\n===================================")
print("SAFEPLANT TRAINING COMPLETED")
print("Model:", MODEL_PATH)
print("Classes:", num_classes)
print("===================================")
