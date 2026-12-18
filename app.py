"""Streamlit app: Lung histopathology classifier (CNN)."""
import json
import pathlib

import numpy as np
import streamlit as st
from PIL import Image

import matplotlib
matplotlib.use("Agg")
from matplotlib import colormaps

BASE = pathlib.Path(__file__).parent
MODEL_DIR = BASE / "model"
SAMPLES = BASE / "samples"

st.set_page_config(page_title="Lung Histopathology CNN", page_icon="🫁", layout="wide")


# ---------------------------------------------------------------- model utils
@st.cache_resource(show_spinner="Loading model…")
def load_model():
    import tensorflow as tf
    model = tf.keras.models.load_model(MODEL_DIR / "lung_cnn.keras")
    meta = json.load(open(MODEL_DIR / "class_names.json"))
    return model, meta


def preprocess(img: Image.Image, size: int) -> np.ndarray:
    img = img.convert("RGB").resize((size, size))
    return np.asarray(img, dtype=np.float32)[None, ...]


def predict(model, batch: np.ndarray) -> np.ndarray:
    return model.predict(batch, verbose=0)[0]


def grad_cam(model, batch: np.ndarray, class_idx: int) -> np.ndarray:
    """Grad-CAM heatmap (H, W) in [0, 1] from the last conv block."""
    import tensorflow as tf
    last_act = [l for l in model.layers if isinstance(l, tf.keras.layers.Activation)][-1]
    gm = tf.keras.Model(model.input, [last_act.output, model.output])
    with tf.GradientTape() as tape:
        conv_out, preds = gm(batch, training=False)
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1))[0].numpy()
    return cam / (cam.max() + 1e-8)


def overlay(img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    size = img.size
    heat = Image.fromarray((cam * 255).astype(np.uint8)).resize(size, Image.BILINEAR)
    rgba = colormaps["jet"](np.asarray(heat) / 255.0)[..., :3]
    base = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return Image.fromarray((((1 - alpha) * base + alpha * rgba) * 255).astype(np.uint8))


# ------------------------------------------------------------------------ UI
st.title("🫁 Lung Histopathology Classifier")
st.caption("A convolutional neural network that classifies lung tissue microscopy "
           "images as **adenocarcinoma**, **squamous cell carcinoma**, or **normal**.")

if not (MODEL_DIR / "lung_cnn.keras").exists():
    st.error("Trained model not found. Run `python train.py` first.")
    st.stop()

model, meta = load_model()
classes, friendly, IMG = meta["classes"], meta["friendly"], meta["img_size"]

tab_pred, tab_perf, tab_about = st.tabs(["🔍 Predict", "📊 Model performance", "ℹ️ About"])

# ------------------------------------------------------------------ predict
with tab_pred:
    left, right = st.columns([1, 1.3], gap="large")

    with left:
        source = st.radio("Image source", ["Upload an image", "Use a sample image"], horizontal=True)
        img = None
        if source == "Upload an image":
            up = st.file_uploader("Histopathology image (JPG / PNG)", type=["jpg", "jpeg", "png"])
            if up is not None:
                img = Image.open(up).convert("RGB")
        else:
            files = sorted(p.name for p in SAMPLES.glob("*.jp*g"))
            if files:
                choice = st.selectbox("Sample", files)
                img = Image.open(SAMPLES / choice).convert("RGB")
                st.caption("Sample file names start with their true class: "
                           "`lungaca` = adenocarcinoma, `lungscc` = squamous cell, `lungn` = normal.")
            else:
                st.info("No sample images found.")
        show_cam = st.toggle("Show Grad-CAM heatmap", value=True,
                             help="Highlights the image regions that most influenced the prediction.")
        if img is not None:
            st.image(img, caption=f"Input ({img.size[0]}×{img.size[1]})", width="stretch")

    with right:
        if img is None:
            st.info("👈 Upload an image or pick a sample to see a prediction.")
        else:
            batch = preprocess(img, IMG)
            probs = predict(model, batch)
            top = int(probs.argmax())
            conf = float(probs[top])

            st.subheader("Prediction")
            if classes[top] == "lung_n":
                st.success(f"**{friendly[top]}**  —  confidence {conf:.1%}")
            else:
                st.error(f"**{friendly[top]}**  —  confidence {conf:.1%}")
            if conf < 0.60:
                st.warning("Low confidence. The image may differ from the training data "
                           "(128×128 H&E-stained lung tissue patches).")

            st.markdown("**Class probabilities**")
            for i in np.argsort(-probs):
                st.progress(float(probs[i]), text=f"{friendly[i]}: {probs[i]:.1%}")

            if show_cam:
                with st.spinner("Computing Grad-CAM…"):
                    cam = grad_cam(model, batch, top)
                st.markdown(f"**Grad-CAM** — regions supporting “{friendly[top]}”")
                c1, c2 = st.columns(2)
                c1.image(img.resize((IMG * 2, IMG * 2)), caption="Original", width="stretch")
                c2.image(overlay(img.resize((IMG * 2, IMG * 2)), cam),
                         caption="Heatmap overlay", width="stretch")

    st.divider()
    st.caption("⚠️ Educational project only. Not a medical device and not for clinical diagnosis.")

# --------------------------------------------------------------- performance
with tab_perf:
    mf = MODEL_DIR / "metrics.json"
    if mf.exists():
        m = json.load(open(mf))
        a, b, c, d = st.columns(4)
        a.metric("Test accuracy", f"{m['test_accuracy']:.1%}")
        b.metric("Train images", m["n_train"])
        c.metric("Validation images", m["n_val"])
        d.metric("Test images", m["n_test"])

        st.markdown("#### Per-class metrics (test set)")
        rows = []
        for cls, fr in zip(classes, friendly):
            r = m["report"][cls]
            rows.append({"Class": fr, "Precision": round(r["precision"], 3),
                         "Recall": round(r["recall"], 3), "F1-score": round(r["f1-score"], 3),
                         "Support": int(r["support"])})
        st.dataframe(rows, hide_index=True, width="stretch")

        p1, p2 = st.columns(2)
        if (MODEL_DIR / "history.png").exists():
            p1.image(str(MODEL_DIR / "history.png"), caption="Training history", width="stretch")
        if (MODEL_DIR / "confusion_matrix.png").exists():
            p2.image(str(MODEL_DIR / "confusion_matrix.png"), caption="Confusion matrix (test set)",
                     width="stretch")
    else:
        st.info("Run `python train.py` to generate metrics.")

# --------------------------------------------------------------------- about
with tab_about:
    st.markdown(f"""
**Dataset** – subset of the LC25000 lung histopathology images: 800 images per class
(adenocarcinoma, squamous cell carcinoma, benign/normal), 128×128 RGB.
Stratified split: 70 % train / 15 % validation / 15 % test.

**Architecture** – 4 × (Conv3×3 → BatchNorm → ReLU → MaxPool) with 16/32/64/128 filters,
Global Average Pooling, Dropout 0.4, Dense 64, Softmax (3 classes). Data augmentation
(flips, rotation, zoom) is applied during training only.

**Training** – Adam (lr 1e-3, reduce-on-plateau), sparse categorical cross-entropy,
best checkpoint selected on validation accuracy.

**Explainability** – Grad-CAM on the last convolutional block.

**Input size used by the model:** {IMG}×{IMG}. Uploaded images are resized automatically.
""")
