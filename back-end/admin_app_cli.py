import os
import re
import sys
import json
import pickle
import numpy as np
import tensorflow as tf


def load_artifacts():
    model = tf.keras.models.load_model(
        os.path.join("./classifier.keras")
    )

    # 2. Reconstruct TextVectorization layer from saved vocabulary
    with open(os.path.join("./vectorizer_vocab.pkl"), "rb") as f:
        vocab = pickle.load(f)

    with open(os.path.join("./model_config.json")) as f:
        config = json.load(f)

    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=config["max_words"],
        output_mode="int",
        output_sequence_length=config["max_len"],
    )
    vectorizer.set_vocabulary(vocab)

    # 3. Load label classes
    with open(os.path.join("./label_classes.json")) as f:
        label_classes = json.load(f)

    return model, vectorizer, label_classes


# ── Text extraction ───────────────────────────────────────────────────────────
def extract_text(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        import fitz
        doc  = fitz.open(file_path)
        text = "\n".join(page.get_text() for page in doc)
        doc.close()
        return text

    elif ext in (".docx", ".doc"):
        from docx import Document
        doc  = Document(file_path)
        return "\n".join(p.text for p in doc.paragraphs)

    elif ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    else:
        raise ValueError(f"Unsupported file type: {ext}. Use PDF, DOCX, or TXT.")


# ── Text cleaning (must match training) ──────────────────────────────────────
def clean_text(text: str) -> str:
    text = re.sub(r'http\S+\s*', ' ', text)
    text = re.sub(r'[^\x00-\x7f]', ' ', text)
    text = re.sub(r'\s+', ' ', text).lower()
    return text.strip()


# ── Predict ───────────────────────────────────────────────────────────────────
def predict(file_path: str, top_k: int = 3):
    # Load artifacts
    model, vectorizer, label_classes = load_artifacts()

    # Extract and clean text
    print(f"📄 Reading: {file_path}")
    raw_text     = extract_text(file_path)
    cleaned_text = clean_text(raw_text)

    if len(cleaned_text) < 30:
        raise ValueError("Resume text is too short to classify.")

    # Vectorize — must be a numpy array of shape (1,)
    input_array = np.array([cleaned_text])
    vectorized  = vectorizer(input_array).numpy()  # shape: (1, max_len)

    # Predict
    probs       = model.predict(vectorized, verbose=0)[0]
    top_indices = np.argsort(probs)[::-1][:top_k]

    # Print results
    print(f"\n🎯 Top-{top_k} Predictions:")
    print("-" * 40)
    for rank, idx in enumerate(top_indices, 1):
        category   = label_classes[idx]
        confidence = probs[idx] * 100
        bar        = "█" * int(confidence / 5)
        print(f"  {rank}. {category:<25} {confidence:5.1f}%  {bar}")
    print("-" * 40)

    return [
        {"rank": i + 1, "category": label_classes[idx], "confidence": round(float(probs[idx]) * 100, 2)}
        for i, idx in enumerate(top_indices)
    ]


# ── Run from command line ─────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_resume.py path/to/resume.pdf")
        sys.exit(1)

    results = predict(sys.argv[1])