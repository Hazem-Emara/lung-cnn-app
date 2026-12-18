"""Train a CNN on the lung histopathology subset (LC25000: aca / scc / normal).

Usage:  python train.py [--epochs 20] [--data data]
Outputs: model/lung_cnn.keras, model/class_names.json, model/metrics.json,
         model/history.png, model/confusion_matrix.png
"""
import argparse, json, os, pathlib, time
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

IMG = 128
SEED = 42
FRIENDLY = {"lung_aca": "Lung Adenocarcinoma",
            "lung_scc": "Lung Squamous Cell Carcinoma",
            "lung_n": "Normal Lung Tissue"}

def load(data_dir):
    root = pathlib.Path(data_dir)
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    X, y = [], []
    for i, c in enumerate(classes):
        for f in sorted((root / c).glob("*.jp*g")):
            X.append(np.asarray(Image.open(f).convert("RGB").resize((IMG, IMG)), dtype=np.uint8))
            y.append(i)
    return np.stack(X), np.array(y), classes

def build_model(n_classes):
    aug = models.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ], name="augmentation")
    inp = layers.Input((IMG, IMG, 3))
    x = layers.Rescaling(1 / 255.0)(inp)
    x = aug(x)
    for f in (16, 32, 64, 128):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return models.Model(inp, out, name="lung_cnn")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--time_budget", type=int, default=0, help="stop after N seconds (resume by re-running)")
    a = ap.parse_args()
    tf.keras.utils.set_random_seed(SEED)

    X, y, classes = load(a.data)
    print("Loaded", X.shape, "classes:", classes)
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.50, stratify=ytmp, random_state=SEED)
    print("train/val/test:", len(Xtr), len(Xva), len(Xte))

    os.makedirs("model", exist_ok=True)
    state_f = "model/state.json"
    if os.path.exists("model/last.keras") and os.path.exists(state_f):
        model = tf.keras.models.load_model("model/last.keras")
        st = json.load(open(state_f))
        print("Resuming from epoch", st["epoch"])
    else:
        model = build_model(len(classes))
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        st = {"epoch": 0, "best": 0.0, "history": {k: [] for k in ("accuracy", "val_accuracy", "loss", "val_loss")}}
    if st["epoch"] == 0:
        model.summary()

    class Run(callbacks.Callback):
        def __init__(s_): super().__init__(); s_.t0 = time.time()
        def on_epoch_end(s_, epoch, logs=None):
            for k in st["history"]: st["history"][k].append(float(logs[k]))
            st["epoch"] = epoch + 1
            if logs["val_accuracy"] >= st["best"]:
                st["best"] = float(logs["val_accuracy"]); s_.model.save("model/lung_cnn.keras")
            s_.model.save("model/last.keras"); json.dump(st, open(state_f, "w"))
            if a.time_budget and time.time() - s_.t0 > a.time_budget:
                s_.model.stop_training = True

    if st["epoch"] < a.epochs:
        cbs = [Run(), callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.5, verbose=1)]
        model.fit(Xtr, ytr, validation_data=(Xva, yva), initial_epoch=st["epoch"], epochs=a.epochs,
                  batch_size=a.batch, callbacks=cbs, verbose=2)
    if st["epoch"] < a.epochs and a.time_budget:
        print(f"PAUSED at epoch {st['epoch']}/{a.epochs}; re-run to continue."); return
    h = type("H", (), {"history": st["history"]})

    best = tf.keras.models.load_model("model/lung_cnn.keras")
    prob = best.predict(Xte, verbose=0)
    pred = prob.argmax(1)
    acc = float((pred == yte).mean())
    rep = classification_report(yte, pred, target_names=classes, output_dict=True)
    print(classification_report(yte, pred, target_names=classes))

    json.dump({"classes": classes, "friendly": [FRIENDLY.get(c, c) for c in classes],
               "img_size": IMG}, open("model/class_names.json", "w"), indent=2)
    json.dump({"test_accuracy": acc, "report": rep,
               "n_train": len(Xtr), "n_val": len(Xva), "n_test": len(Xte)},
              open("model/metrics.json", "w"), indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(h.history["accuracy"], label="train"); ax[0].plot(h.history["val_accuracy"], label="val")
    ax[0].set_title("Accuracy"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(h.history["loss"], label="train"); ax[1].plot(h.history["val_loss"], label="val")
    ax[1].set_title("Loss"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig("model/history.png", dpi=120); plt.close(fig)

    cm = confusion_matrix(yte, pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=30)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Test accuracy {acc:.3f}")
    fig.tight_layout(); fig.savefig("model/confusion_matrix.png", dpi=120); plt.close(fig)
    print("Saved model and metrics. Test accuracy:", acc)

if __name__ == "__main__":
    main()
