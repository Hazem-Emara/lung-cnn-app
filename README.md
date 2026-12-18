# Lung Histopathology Classifier — CNN + Streamlit

Classifies 128×128 H&E lung tissue images into:
**Adenocarcinoma (lung_aca)**, **Squamous cell carcinoma (lung_scc)**, **Normal (lung_n)**.

## Files
| File | Purpose |
|------|---------|
| `train.py` | Loads the dataset, trains the CNN, saves model + metrics + plots into `model/` |
| `app.py` | Streamlit web app (upload / sample → prediction, probabilities, Grad-CAM, metrics) |
| `model/` | Trained model (`lung_cnn.keras`), class names, metrics, plots |
| `samples/` | 12 example images for the app's demo mode |
| `requirements.txt` | Python dependencies |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## (Optional) Re-train
Put the dataset folder as `data/` (containing `lung_aca/`, `lung_scc/`, `lung_n/`) then:
```bash
python train.py --epochs 20
```

## Deploy on Streamlit Community Cloud (free)
1. Create a GitHub repo and push **all files in this folder** (model file is only ~1.4 MB).
2. Go to https://share.streamlit.io → **New app** → select the repo, branch, and `app.py`.
3. Click **Deploy**. Streamlit installs `requirements.txt` automatically.

> If the cloud build complains about the Python version, set Python 3.11 or 3.12 in *Advanced settings*.

## Results (held-out test set, 360 images)
Test accuracy **92.8%**. Normal tissue: 100% precision/recall. Most errors are
adenocarcinoma ↔ squamous cell confusion.

*Educational project only — not a medical device.*
