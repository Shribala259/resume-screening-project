"""
app.py
======
The main Flask web application.
Run with:  python app.py
Then open: http://127.0.0.1:5000
"""

import os
import re
import pickle
import io

from flask import Flask, render_template, request, jsonify

# ── PDF and text extraction ───────────────────────────────────────────────────
try:
    import pdfplumber          # pip install pdfplumber
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024   # 5 MB upload limit


# ── Load saved model artifacts ────────────────────────────────────────────────
MODEL_DIR = "model"

def load_artifacts():
    required = ["clf.pkl", "tfidf.pkl", "category_mapping.pkl"]
    missing  = [f for f in required if not os.path.exists(os.path.join(MODEL_DIR, f))]
    if missing:
        raise FileNotFoundError(
            f"Missing model files: {missing}\n"
            "Please run: python train_model.py"
        )
    with open(os.path.join(MODEL_DIR, "clf.pkl"), "rb") as f:
        clf = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "tfidf.pkl"), "rb") as f:
        tfidf = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "category_mapping.pkl"), "rb") as f:
        category_mapping = pickle.load(f)
    return clf, tfidf, category_mapping

try:
    clf, tfidf, category_mapping = load_artifacts()
    MODEL_LOADED = True
    print("✓ Model loaded successfully")
except FileNotFoundError as e:
    MODEL_LOADED = False
    print(f"⚠  {e}")


# ── Helper functions ──────────────────────────────────────────────────────────
def clean_resume(txt: str) -> str:
    """Identical cleaning pipeline used during training."""
    txt = re.sub(r'http\S+\s', ' ', txt)
    txt = re.sub(r'RT|cc', ' ', txt)
    txt = re.sub(r'#\S+\s', ' ', txt)
    txt = re.sub(r'@\S+', '  ', txt)
    txt = re.sub(r'[!"#$%&\'()*+,-./:;<=>?@\[\]^_`{|}~]', ' ', txt)
    txt = re.sub(r'[^\x00-\x7f]', ' ', txt)
    txt = re.sub(r'\s+', ' ', txt)
    return txt.strip()


def extract_text_from_file(file) -> str:
    """Extract plain text from an uploaded PDF or TXT file."""
    filename = file.filename.lower()

    if filename.endswith(".txt"):
        raw = file.read()
        return raw.decode("utf-8", errors="ignore")

    if filename.endswith(".pdf"):
        if not PDF_SUPPORT:
            raise RuntimeError(
                "pdfplumber is not installed. "
                "Run: pip install pdfplumber"
            )
        raw_bytes = file.read()
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
        return "\n".join(pages)

    raise ValueError("Unsupported file type. Please upload a .pdf or .txt file.")


def predict_category(text: str):
    """Clean → vectorize → predict → decode label."""
    cleaned   = clean_resume(text)
    features  = tfidf.transform([cleaned])
    pred_id   = clf.predict(features)[0]
    pred_name = category_mapping.get(int(pred_id), "Unknown")
    return pred_name, cleaned


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", model_loaded=MODEL_LOADED)


@app.route("/predict", methods=["POST"])
def predict():
    if not MODEL_LOADED:
        return jsonify({
            "success": False,
            "error":   "Model not loaded. Please run python train_model.py first."
        }), 500

    # ── Validate upload ───────────────────────────────────────────────────────
    if "resume" not in request.files:
        return jsonify({"success": False, "error": "No file uploaded."}), 400

    file = request.files["resume"]
    if file.filename == "":
        return jsonify({"success": False, "error": "No file selected."}), 400

    allowed = (".pdf", ".txt")
    if not file.filename.lower().endswith(allowed):
        return jsonify({
            "success": False,
            "error":   "Only .pdf and .txt files are accepted."
        }), 400

    # ── Extract, clean, predict ───────────────────────────────────────────────
    try:
        raw_text = extract_text_from_file(file)
    except (ValueError, RuntimeError) as e:
        return jsonify({"success": False, "error": str(e)}), 400

    if len(raw_text.strip()) < 50:
        return jsonify({
            "success": False,
            "error":   "The file appears to be empty or has very little text."
        }), 400

    category, cleaned_text = predict_category(raw_text)

    word_count    = len(cleaned_text.split())
    preview_words = cleaned_text.split()[:60]
    preview       = " ".join(preview_words) + ("…" if len(preview_words) >= 60 else "")

    return jsonify({
        "success":    True,
        "category":   category,
        "word_count": word_count,
        "preview":    preview,
        "filename":   file.filename,
    })


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True)
