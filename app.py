
import os

# Limit TensorFlow CPU usage on small hosting instances.
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"

import json
import logging
import time
import uuid
from pathlib import Path

import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "safeplant_model.keras"
CLASS_PATH = BASE_DIR / "models" / "class_names.json"
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "safeplant-local-secret")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

ALLOWED = {".jpg", ".jpeg", ".png", ".webp"}
IMAGE_SIZE = (160, 160)
CONFIDENCE_THRESHOLD = 60.0

logging.basicConfig(level=logging.INFO)

try:
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
except RuntimeError:
    app.logger.warning("TensorFlow threading was already initialized.")

model = None
class_names = []


def load_model_once():
    global model, class_names

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model missing: {MODEL_PATH}")

    if not CLASS_PATH.exists():
        raise FileNotFoundError(f"Class names missing: {CLASS_PATH}")

    class_names = json.loads(CLASS_PATH.read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    if model.output_shape[-1] != len(class_names):
        raise ValueError("Model output count does not match class names.")

    app.logger.info("SafePlant model loaded successfully.")


def predict_image(path):
    with Image.open(path) as source:
        image = source.convert("RGB").resize(IMAGE_SIZE)

    array = np.asarray(image, dtype=np.float32)
    batch = np.expand_dims(array, axis=0)

    # Direct inference avoids the extra Keras predict() machinery.
    output = model(batch, training=False)
    probabilities = np.asarray(output)[0]

    indices = np.argsort(probabilities)[::-1][:3]

    results = [
        {
            "name": class_names[int(i)].replace("___", " — ").replace("_", " "),
            "confidence": float(probabilities[i]) * 100
        }
        for i in indices
    ]

    return results


try:
    load_model_once()
except Exception:
    app.logger.exception("SafePlant model initialization failed.")
    model = None


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        ready=model is not None,
        result=None,
        image_url=None
    )


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        app.logger.error("Prediction requested but model is unavailable.")
        flash("AI model is temporarily unavailable. Please try again later.")
        return redirect(url_for("index"))

    uploaded = request.files.get("leaf_image")

    if not uploaded or not uploaded.filename:
        flash("Choose a leaf image first.")
        return redirect(url_for("index"))

    suffix = Path(uploaded.filename).suffix.lower()

    if suffix not in ALLOWED:
        flash("Please upload JPG, PNG, or WEBP.")
        return redirect(url_for("index"))

    filename = f"{uuid.uuid4().hex}.jpg"
    destination = UPLOAD_DIR / filename

    try:
        with Image.open(uploaded.stream) as source:
            image = source.convert("RGB")
            image.thumbnail((1600, 1600))
            image.save(destination, format="JPEG", quality=85)

        start_time = time.time()
        results = predict_image(destination)
        elapsed = time.time() - start_time

        app.logger.info("Prediction completed in %.2f seconds.", elapsed)

    except (UnidentifiedImageError, OSError, ValueError) as exc:
        destination.unlink(missing_ok=True)
        app.logger.warning("Image processing failed: %s", exc)
        flash("That image could not be read. Try another clear leaf photo.")
        return redirect(url_for("index"))

    except Exception:
        destination.unlink(missing_ok=True)
        app.logger.exception("Prediction failed.")
        flash("Image analysis failed. Please try again.")
        return redirect(url_for("index"))

    uncertain = results[0]["confidence"] < CONFIDENCE_THRESHOLD

    return render_template(
        "index.html",
        ready=True,
        result=results,
        image_url=url_for("uploaded", filename=filename),
        uncertain=uncertain
    )


@app.route("/uploads/<filename>")
def uploaded(filename):
    return send_from_directory(UPLOAD_DIR, filename)


@app.errorhandler(413)
def too_large(_):
    flash("Image is too large. Maximum upload size is 8 MB.")
    return redirect(url_for("index"))


@app.route("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None
    }


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
