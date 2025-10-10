from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import os, uuid, base64

# ----------------- Config -----------------
APP_ROOT = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(APP_ROOT, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = os.path.join(APP_ROOT, "skin_disease_model.h5")
TARGET_SIZE = (128, 128)   # must match training size
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ----------------- Load model -----------------
try:
    model = load_model(MODEL_PATH)
    print("✅ Model loaded:", MODEL_PATH)
except Exception as e:
    model = None
    print("❌ Error loading model:", e)

# ----------------- Labels -----------------
# Replace these with your actual class names or load from file
labels = [
    "Eczema",
    "Melanoma",
    "Atopic Dermatitis",
    "Basal Cell Carcinoma (BCC)",
    "Melanocytic Nevi (NV)",
    "Benign Keratosis-like Lesions (BKL)",
    "Psoriasis",
    "Seborrheic Keratoses",
    "Tinea Ringworm & Fungal Infections",
    "Warts & Viral Infections"
]

# ----------------- Skin detection -----------------
def is_skin_image(img):
    """
    Checks if the image has enough skin-colored pixels.
    img: PIL.Image in RGB mode
    Returns True if likely skin, False otherwise
    """
    img = img.resize((128, 128))
    rgb = np.array(img)
    # simple skin color range in RGB
    lower = np.array([45, 34, 30])
    upper = np.array([255, 200, 170])
    mask = np.all((rgb >= lower) & (rgb <= upper), axis=-1)
    skin_ratio = np.sum(mask) / (128*128)
    return skin_ratio > 0.05  # at least 5% skin pixels

# ----------------- Routes -----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # ----------------- Handle uploaded file -----------------
    if 'file' in request.files and request.files['file'].filename != '':
        file = request.files['file']
        filename = secure_filename(file.filename)
        unique_name = f"{uuid.uuid4().hex}_{filename}"
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
        file.save(save_path)

    # ----------------- Handle captured photo -----------------
    elif 'captured_image' in request.form and request.form['captured_image'] != '':
        data_url = request.form['captured_image']
        header, encoded = data_url.split(",", 1)
        data = base64.b64decode(encoded)
        unique_name = f"{uuid.uuid4().hex}.jpg"
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
        with open(save_path, "wb") as f:
            f.write(data)

    else:
        return render_template("index.html", error="❌ No image provided.")

    # ----------------- Open image -----------------
    img = Image.open(save_path).convert("RGB")

    # ----------------- Skin detection -----------------
    if not is_skin_image(img):
        return render_template("index.html",
                               error="❌ This does not appear to be a skin image.")

    # ----------------- Resize & normalize -----------------
    img = img.resize(TARGET_SIZE)
    x = np.array(img) / 255.0
    x = np.expand_dims(x, 0)

    # ----------------- Predict -----------------
    preds = model.predict(x)
    pred_idx = int(np.argmax(preds))
    confidence = float(np.max(preds)) * 100.0
    pred_label = labels[pred_idx] if pred_idx < len(labels) else f"class_{pred_idx}"

    return render_template("index.html",
                           prediction=pred_label,
                           confidence=round(confidence, 2),
                           image_path=os.path.join("static", "uploads", unique_name))

# ----------------- Run app -----------------
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
