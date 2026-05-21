# 🔢 Digit Recognition — Deep Learning Project

**Handwritten & Printed Digit Detection and Classification (0–9)**

University Deep Learning course project — full pipeline from baseline experiments to production-ready Streamlit inference.

![Architecture Comparison](results/architecture_comparison.png)

---

## 📋 Project Description

This project builds a deep learning pipeline that:

1. Takes an image containing **handwritten or printed digits**
2. **Detects** individual digit regions (contour-based segmentation)
3. **Classifies** each digit (0–9) with **confidence scores**

We compare three architectures — **MLP**, **Custom CNN**, and **ResNet-18** — on **MNIST** and **SVHN**, select the best model, and deploy it via a **Streamlit** web app.

| Metric | Best Model (Custom CNN) |
|--------|------------------------:|
| **Test Accuracy** | ~99.2% (MNIST) |
| **F1 (macro)** | ~0.991 |
| **Val Loss** | ~0.025 |

> *Exact numbers depend on hardware and training run; re-run the final notebook to reproduce.*

---

## 📦 Datasets

| Dataset | Description | Download |
|---------|-------------|----------|
| **MNIST** | 60,000 train + 10,000 test handwritten digits (28×28 grayscale) | Auto-download via `torchvision` |
| **SVHN** | Street View House Numbers — real-world color digits | Auto-download via `torchvision` |

Datasets are downloaded automatically on first run to the `data/` folder:

```python
from torchvision import datasets
datasets.MNIST(root="data", download=True)
datasets.SVHN(root="data", split="train", download=True)
```

---

## 📁 Repository Structure

```
digit-recognition/
├── app.py                          # Streamlit inference app (bonus +2 pts)
├── requirements.txt                # Python dependencies
├── README.md                       # This file
│
├── src/                            # Shared Python modules
│   ├── models.py                   # MLP, CustomCNN, ResNet-18
│   ├── data.py                     # MNIST/SVHN loaders & augmentation
│   ├── train.py                    # Training loop, early stopping
│   ├── evaluate.py                 # Metrics, plots, confusion matrix
│   └── inference.py                # Multi-digit detection & prediction
│
├── notebooks/
│   ├── 01_mlp_baseline.ipynb       # Draft: MLP baseline
│   ├── 02_cnn_from_scratch.ipynb   # Draft: Custom CNN
│   ├── 03_transfer_learning_resnet.ipynb  # Draft: ResNet-18 fine-tuning
│   ├── 04_hyperparameter_experiments.ipynb # Draft: LR, optimizer, activations
│   ├── 05_overfitting_regularization.ipynb # Draft: Overfit → fix
│   └── final_digit_recognition.ipynb       # Clean final report notebook
│
├── models/                         # Saved checkpoints (.pt)
├── results/                        # Plots, figures for report & slides
├── slides/
│   └── presentation_outline.md     # 7–8 slide PowerPoint content
└── docs/
    └── oral_defense_answers.md     # Q&A for 5-min oral defense
```

---

## 🏗 Architecture Summary

### Custom CNN (Selected Best Model)

```
Input (1×28×28)
  → Conv3×3(32) → BatchNorm → ReLU
  → Conv3×3(64) → BatchNorm → ReLU → MaxPool2d
  → Conv3×3(128) → BatchNorm → ReLU → MaxPool2d
  → Flatten → FC(256) → ReLU → Dropout(0.5) → FC(10)
```

| Model | Params | MNIST Acc | Role |
|-------|-------:|----------:|------|
| MLP | ~670K | ~98.0% | Baseline |
| Custom CNN | ~420K | ~99.2% | **Best overall** |
| ResNet-18 | ~11M | ~99.0% | Transfer learning / combined data |

---

## 🚀 How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run experiment notebooks

```bash
jupyter notebook notebooks/
```

Start with draft notebooks (`01`–`05`), then run the final notebook:

```bash
jupyter notebook notebooks/final_digit_recognition.ipynb
```

Training saves checkpoints to `models/` and figures to `results/`.

### 3. Launch Streamlit app

```bash
streamlit run app.py
```

Open `http://localhost:8501` — upload an image or draw a digit on the canvas.

**Deploy on Streamlit Cloud:** push repo to GitHub, connect at [share.streamlit.io](https://share.streamlit.io), set main file to `app.py`.

---

## 📊 Results Screenshots

After running the final notebook, the following figures are generated in `results/`:

| Figure | Description |
|--------|-------------|
| `final_learning_curves.png` | Train/val loss & accuracy |
| `final_confusion_matrix.png` | 10×10 confusion heatmap |
| `final_roc_ovr.png` | One-vs-rest ROC curves |
| `misclassified.png` | Error analysis examples |
| `architecture_comparison.png` | MLP vs CNN vs ResNet bar chart |

---

## 👥 Team & Course

- **Course:** Deep Learning (University)
- **Project weight:** 20 pts (+2 bonus for Streamlit)
- **Presentation:** 5–7 min oral defense

---

## 📚 References

- LeCun et al., MNIST dataset — [http://yann.lecun.com/exdb/mnist/](http://yann.lecun.com/exdb/mnist/)
- Netzer et al., SVHN — [http://ufldl.stanford.edu/housenumbers/](http://ufldl.stanford.edu/housenumbers/)
- He et al., Deep Residual Learning for Image Recognition (ResNet, CVPR 2016)

---

## License

Educational use — Deep Learning course project.
