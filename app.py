import json
import os
import uuid
from pathlib import Path

import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, redirect, url_for, flash
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "safeplant_model.keras"
CLASS_PATH = BASE_DIR / "models" / "class_names.json"
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-before-deployment")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
ALLOWED = {".jpg", ".jpeg", ".png", ".webp"}
IMAGE_SIZE = (160, 160)
CONFIDENCE_THRESHOLD = 0.60

model = None
class_names = []

def load_model_once():
    global model, class_names
    if not MODEL_PATH.exists() or not CLASS_PATH.exists():
        return
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    class_names = json.loads(CLASS_PATH.read_text(encoding="utf-8"))

load_model_once()

def predict_image(path):
    image = Image.open(path).convert("RGB").resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32)
    batch = np.expand_dims(array, axis=0)
    probabilities = model.predict(batch, verbose=0)[0]
    indices = np.argsort(probabilities)[::-1][:3]
    results = [
        {"name": class_names[int(i)].replace("___", " — ").replace("_", " "),
         "confidence": float(probabilities[i]) * 100}
        for i in indices
    ]
    return results

@app.route("/", methods=["GET"])
def index():
    ready = model is not None
    return render_template("index.html", ready=ready, result=None, image_url=None)

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        flash("The trained model is not installed yet. Follow the README training steps first.")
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
        image = Image.open(uploaded.stream).convert("RGB")
        image.thumbnail((1600, 1600))
        image.save(destination, format="JPEG", quality=90)
        results = predict_image(destination)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        destination.unlink(missing_ok=True)
        app.logger.warning("Image processing failed: %s", exc)
        flash("That image could not be read. Try another clear leaf photo.")
        return redirect(url_for("index"))
    top = results[0]
    uncertain = top["confidence"] < CONFIDENCE_THRESHOLD * 100
    return render_template(
        "index.html", ready=True, result=results, image_url=url_for("uploaded", filename=filename),
        uncertain=uncertain
    )

@app.route("/uploads/<filename>")
def uploaded(filename):
    from flask import send_from_directory
    return send_from_directory(UPLOAD_DIR, filename)

@app.errorhandler(413)
def too_large(_):
    flash("Image is too large. Maximum upload size is 8 MB.")
    return redirect(url_for("index"))

@app.route("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
