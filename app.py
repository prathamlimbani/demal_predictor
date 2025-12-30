from flask import Flask, render_template, request, send_file, redirect, url_for, flash
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import os, uuid, base64, json, sqlite3
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from datetime import datetime

# ----------------- Config -----------------
APP_ROOT = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(APP_ROOT, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

DB_PATH = os.path.join(APP_ROOT, "scan_history.db")
MODEL_PATH = os.path.join(APP_ROOT, "skin_disease_model.h5")
TARGET_SIZE = (128, 128)
ALLOWED_EXT = {"png", "jpg", "jpeg", "bmp", "gif"}

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.secret_key = "replace-with-your-secret-key"  # change for production

# ----------------- Load model -----------------
model = load_model(MODEL_PATH)

labels = [
    "Eczema",
    "Melanoma",
    "Atopic Dermatitis",
    "Basal Cell Carcinoma (BCC)",
    "Melanocytic Nevi (NV)",
    "Benign Keratosis-like Lesions (BKL)",
    "Psoriasis/Lichen Planus",
    "Seborrheic Keratoses / Benign Tumors",
    "Fungal Infections (Tinea/Candidiasis)",
    "Warts/Molluscum (Viral)"
]

# ----------------- DB helpers -----------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            top_class TEXT,
            confidence REAL,
            created_at TEXT
        )
    ''')
    conn.commit()
    conn.close()

def add_history(filename, top_class, confidence):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('INSERT INTO history (filename, top_class, confidence, created_at) VALUES (?,?,?,?)',
              (filename, top_class, confidence, datetime.now().strftime('%Y-%m-%d %H:%M:%S')))
    conn.commit()
    conn.close()

def get_history(limit=20):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT filename, top_class, confidence, created_at FROM history ORDER BY id DESC LIMIT ?', (limit,))
    rows = c.fetchall()
    conn.close()
    return [{"filename": r[0], "top_class": r[1], "confidence": r[2], "created_at": r[3]} for r in rows]

# Initialize DB
init_db()

# ----------------- Utilities -----------------
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT

def is_skin_image(img: Image.Image):
    """Simple skin-ish pixel ratio test (fast heuristic)."""
    img_small = img.resize((128, 128))
    rgb = np.array(img_small)
    lower = np.array([45, 34, 30])
    upper = np.array([255, 200, 170])
    mask = np.all((rgb >= lower) & (rgb <= upper), axis=-1)
    skin_ratio = np.sum(mask) / (128 * 128)
    return skin_ratio > 0.03  # lowered threshold for fewer false negatives

def make_prediction(image_path):
    img = Image.open(image_path).convert("RGB")
    img_resized = img.resize(TARGET_SIZE)
    x = np.expand_dims(np.array(img_resized) / 255.0, 0)
    preds = model.predict(x)[0]
    class_probabilities = {labels[i]: round(float(preds[i] * 100), 2) for i in range(len(labels))}
    sorted_probabilities = sorted(class_probabilities.items(), key=lambda x: x[1], reverse=True)
    return sorted_probabilities

# ----------------- Routes -----------------
@app.route("/", methods=["GET"])
def index():
    history = get_history()
    # no serverData by default
    return render_template("index.html", history=history, probabilities=None, image_path=None, serverData=None)

@app.route("/predict", methods=["POST"])
def predict():
    # Accept a file upload or a captured (base64) image
    save_path = None
    unique_name = None

    # 1) regular file upload
    if 'file' in request.files and request.files['file'].filename != '':
        file = request.files['file']
        if not allowed_file(file.filename):
            return render_template("index.html", error="Unsupported file type.", history=get_history())
        filename = secure_filename(file.filename)
        unique_name = f"{uuid.uuid4().hex}_{filename}"
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
        file.save(save_path)

    # 2) captured camera input as data URL
    elif 'captured_image' in request.form and request.form['captured_image'] != '':
        data_url = request.form['captured_image']
        try:
            header, encoded = data_url.split(",", 1)
            data = base64.b64decode(encoded)
        except Exception:
            return render_template("index.html", error="Invalid captured image format.", history=get_history())
        unique_name = f"{uuid.uuid4().hex}.jpg"
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
        with open(save_path, "wb") as f:
            f.write(data)
    else:
        return render_template("index.html", error="No image provided.", history=get_history())

    # Quick skin check
    try:
        img = Image.open(save_path).convert("RGB")
    except Exception:
        return render_template("index.html", error="Cannot open image. Try another file.", history=get_history())

    if not is_skin_image(img):
        # keep the saved image so user can re-check; but inform them
        return render_template("index.html", error="This does not appear to be a skin image. Try a clearer photo.", history=get_history(), image_path=os.path.join("static", "uploads", unique_name))

    # Predict
    sorted_probabilities = make_prediction(save_path)
    top_class, top_conf = sorted_probabilities[0]

    # Add to history DB
    add_history(unique_name, top_class, top_conf)

    # Prepare serverData (JSON) for the frontend to consume without scraping HTML
    server_payload = {
        "probabilities": sorted_probabilities,
        "image_path": os.path.join("static", "uploads", unique_name),
        "filename": unique_name,
        "top_class": top_class,
        "top_confidence": top_conf
    }

    history = get_history()
    return render_template("index.html",
                           probabilities=sorted_probabilities,
                           image_path=server_payload["image_path"],
                           history=history,
                           serverData=json.dumps(server_payload))

@app.route("/download_report/<filename>", methods=["GET"])
def download_report(filename):
    # sanitize filename (basic)
    filename = secure_filename(filename)
    image_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    if not os.path.exists(image_path):
        return "File not found.", 404

    # re-run prediction to ensure report matches current model (idempotent)
    sorted_probabilities = make_prediction(image_path)
    # Build PDF using reportlab Platypus
    pdf_name = os.path.join(app.config["UPLOAD_FOLDER"], f"report_{filename}.pdf")
    doc = SimpleDocTemplate(pdf_name, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    elements = []

    title = Paragraph("DermalScan — Dermatology Prediction Report", styles["Title"])
    elements.append(title)
    elements.append(Spacer(1, 12))

    meta = Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["Normal"])
    elements.append(meta)
    elements.append(Spacer(1, 12))

    # Insert image (scaled)
    try:
        rl_img = RLImage(image_path, width=3*inch, height=3*inch)
        elements.append(rl_img)
    except Exception:
        pass
    elements.append(Spacer(1, 12))

    # Warning/disclaimer
    warning = Paragraph("<b>Disclaimer:</b> This is an automated prediction (demo). Not a clinical diagnosis. Please consult a dermatologist for expert opinion.", styles["Italic"])
    elements.append(warning)
    elements.append(Spacer(1, 12))

    # Table of classes and probabilities
    table_data = [["Class", "Probability (%)"]]
    for name, prob in sorted_probabilities:
        table_data.append([name, f"{prob} %"])

    t = Table(table_data, colWidths=[4.2 * inch, 1.8 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f2f2f2")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
    ]))
    elements.append(t)
    elements.append(Spacer(1, 18))

    notes = Paragraph("Notes: Good lighting, focused close-up of the lesion, and minimal obstructions (hairs, clothing) typically improve prediction accuracy.", styles["Normal"])
    elements.append(notes)

    doc.build(elements)

    return send_file(pdf_name, as_attachment=True)

@app.route("/clear_history", methods=["POST"])
def clear_history():
    # Simple endpoint to clear local DB history (adds safety)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('DELETE FROM history')
    conn.commit()
    conn.close()
    flash("History cleared.")
    return redirect(url_for('index'))

if __name__ == "__main__":
    # in production set debug=False and use a WSGI server
    app.run(debug=True, host="0.0.0.0", port=5000)
