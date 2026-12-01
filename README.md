# VisionInspect — AI-Based Industrial Surface Defect Detection

**VisionInspect** (`AI-Powered Industrial Surface Inspection`) is an end-to-end computer vision and deep learning application built with **TensorFlow/Keras**, **OpenCV**, **Scikit-learn**, **SQLite**, and **Streamlit** to detect, classify, explain, and log hot-rolled steel strip surface defects across six industrial categories.

---

## 1. Project Introduction

Automated visual inspection is a core requirement in steel manufacturing, where high-speed rolling lines make manual visual quality checks slow, fatiguing, and inconsistent. **VisionInspect** implements a complete, reproducible ML workflow: from dataset validation and leakage-safe splitting to training two distinct CNN architectures, quantitative model evaluation, **Grad-CAM** explainability, **SQLite** audit logging, and **PDF/CSV/JSON** inspection report generation.

## 2. Problem Statement

Given an image of a hot-rolled steel strip surface, classify it into one of six standard NEU defect categories:

1. **Crazing** (`Cr`)
2. **Inclusion** (`In`)
3. **Patches** (`Pa`)
4. **Pitted Surface** (`PS`)
5. **Rolled-in Scale** (`RS`)
6. **Scratches** (`Sc`)

## 3. Project Objectives

- Build a reproducible dataset discovery, exact-hash deduplication, and stratified splitting pipeline (`70% / 15% / 15%`) without train/validation/test leakage.
- Implement and train two genuinely different Deep Learning models in TensorFlow/Keras:
  - **Model A:** A 4-block **Custom CNN** built from scratch.
  - **Model B:** A **ResNet50 Transfer Learning** model with ImageNet initialization and optional Stage-2 fine-tuning.
- Compare both models strictly from real test-set predictions (Accuracy, Macro & Weighted Precision/Recall/F1-score, per-class metrics, confusion matrices, and learning curves).
- Provide genuine **Grad-CAM** heatmaps and surface overlays for visual explainability.
- Deliver a polished multipage **Streamlit** application backed by **SQLite** history and downloadable **PDF / CSV / JSON** reports.

## 4. Features

- **Flexible NEU Dataset Pipeline:** Supports class subfolders, Kaggle `NEU-DET` `train/validation` trees, flat filename prefixes (`Cr_*.bmp`, `PS_*.bmp`, etc.), and `labels.csv` manifests.
- **Exact Deduplication & Class Weighting:** Computes SHA-256 hashes before splitting and applies balanced class weights during training.
- **Shared Preprocessing Contract:** `src/data/preprocessing.py` guarantees identical preprocessing across training, evaluation, inference, and Grad-CAM.
- **Two Distinct Architectures:** Custom CNN from scratch (`last_conv` Grad-CAM target) and ResNet50 transfer learning (`conv5_block3_out` Grad-CAM target) with optional top-layer fine-tuning.
- **Multipage Streamlit UI:** Dashboard, Image Inspection, Model Evaluation, Dataset Explorer, and Inspection History.
- **Privacy-First SQLite Logging & Exports:** Processes uploaded images in memory by default (`save_uploaded_images: false`) and exports structured PDF, CSV, and JSON inspection reports.

## 5. Technologies Used

- **Python 3.12** (recommended; see Section 11 for Windows ARM64 + WSL2 architecture details)
- **TensorFlow / Keras** (`>=2.18.0,<2.20.0`)
- **NumPy** (`>=1.26.4,<2.2.0`) & **Pandas** (`>=2.2.0,<3.0.0`)
- **OpenCV Headless** (`>=4.9.0,<5.0.0`) & **Pillow**
- **Scikit-learn** (`>=1.5.0,<2.0.0`)
- **Matplotlib** (`>=3.8.0,<4.0.0`)
- **Streamlit** (`>=1.36.0,<2.0.0`)
- **SQLite** (Python standard library `sqlite3`)
- **PyYAML** & **pytest**

## 6. System Architecture

```text
Raw Images (data/dataset/)
   │
   ▼  scripts/prepare_dataset.py (SHA-256 deduplication + stratified split)
data/splits.csv
   │
   ├──► scripts/train_cnn.py        ──► models/saved/custom_cnn.keras
   ├──► scripts/train_resnet.py     ──► models/saved/resnet50_transfer.keras (+ fine-tuned)
   └──► scripts/evaluate_models.py  ──► results/evaluation_summary.json + plots
                                            │
                                            ▼
Uploaded Image ──► src/data/preprocessing.py ──► DefectPredictor ──► Grad-CAM
                                                       │                │
                                                       ▼                ▼
                                                SQLite History    PDF/CSV/JSON Report
```

## 7. Project Folder Structure

```text
VisionInspect/
├── app.py                          # Streamlit multipage entrypoint (st.navigation)
├── requirements.txt                # Mutually compatible Python 3.12 dependencies
├── README.md                       # Complete project documentation
├── .gitignore                      # Excludes .venv, datasets, weights, local DB, reports
├── config/
│   └── config.yaml                 # Centralized paths, hyperparameters, and class taxonomy
├── docs/
│   └── ENVIRONMENT_SETUP.md        # Detailed Windows ARM64 / WSL2 Ubuntu ARM64 setup guide
├── data/
│   ├── README.md                   # Dataset source and folder layout instructions
│   └── dataset/                    # Place downloaded NEU dataset here (not bundled)
├── models/
│   ├── saved/                      # Trained .keras checkpoints stored here
│   └── README.md
├── src/
│   ├── data/
│   │   ├── dataset_loader.py       # Discovery, SHA-256 deduplication, stratified splitting
│   │   ├── preprocessing.py        # Shared CNN/ResNet50 preprocessing & tf.data loader
│   │   └── dataset_analysis.py     # Dataset statistics, distribution & sample grid plots
│   ├── models/
│   │   ├── cnn_model.py            # Custom 4-block CNN architecture (from scratch)
│   │   ├── resnet_model.py         # ResNet50 ImageNet transfer learning architecture
│   │   ├── train.py                # Shared training loop, callbacks, and history plots
│   │   ├── fine_tune.py            # Stage-2 ResNet50 top-layer fine-tuning
│   │   └── inference.py            # DefectPredictor inference wrapper
│   ├── evaluation/
│   │   ├── metrics.py              # Accuracy, macro/weighted P/R/F1, confusion matrix plots
│   │   └── evaluate.py             # Held-out test evaluation across saved models
│   ├── explainability/
│   │   └── gradcam.py              # Grad-CAM computation and heatmap overlay
│   ├── database/
│   │   ├── db.py                   # SQLite schema & connection management
│   │   └── history.py              # CRUD, search/filtering, and CSV export
│   └── utils/
│       ├── helpers.py              # Config, paths, seeds, TF availability diagnostics
│       ├── reporting.py            # PDF, CSV, and JSON inspection report generator
│       └── ui.py                   # Shared Streamlit CSS theme and sidebar status
├── pages/
│   ├── 1_Dashboard.py              # Overview, defect taxonomy, readiness, quick navigation
│   ├── 2_Image_Inspection.py       # Upload, predict, Grad-CAM, and download report
│   ├── 3_Model_Evaluation.py       # Saved metric comparison, confusion matrices, curves
│   ├── 4_Dataset_Explorer.py       # Dataset counts, dimensions, and sample grids
│   └── 5_Inspection_History.py     # Searchable SQLite log and CSV export
├── scripts/
│   ├── prepare_dataset.py
│   ├── analyze_dataset.py
│   ├── train_cnn.py
│   ├── train_resnet.py
│   ├── evaluate_models.py
│   └── generate_sample_report.py
├── results/                        # Saved JSON summaries and evaluation plots
├── reports/                        # CLI-exported sample reports
└── tests/
    ├── test_preprocessing.py
    ├── test_database.py
    ├── test_inference.py
    └── test_gradcam.py
```

## 8. Dataset Source

The **NEU Surface Defect Database** (collected by Prof. Kechen Song & Prof. Yunhui Yan, Northeastern University; *Applied Surface Science*, 2013) contains 1,800 grayscale images (300 images per class across 6 classes, 200×200 px).

Because academic mirrors and Kaggle require manual download or authentication, the dataset is **not bundled** in this repository or ZIP archive. Obtain it from:
- **Kaggle:** Search for `NEU Surface Defect Database` (`kaustubhdikshit/neu-surface-defect-database`) or `NEU Metal Surface Defects Data` on [https://www.kaggle.com](https://www.kaggle.com).
- **Academic Reference:** Northeastern University Faculty Portal (Song & Yan, 2013).

## 9. Dataset Setup Instructions

1. Download and extract the NEU dataset into `data/dataset/` (see [data/README.md](data/README.md) for all supported folder/CSV layouts).
2. Run dataset validation, exact-hash deduplication, and stratified splitting from the repository root:

```bash
python scripts/prepare_dataset.py
python scripts/analyze_dataset.py
```

### Splitting & Leakage Notes
- `prepare_dataset.py` removes **exact** byte-level duplicates via SHA-256 hashing before creating a deterministic `70% / 15% / 15%` stratified split (`random_seed: 42`).
- **Known limitation:** Public NEU releases do not include source steel-coil IDs or capture timestamps. Near-duplicate patches cropped from the same physical steel strip cannot be grouped automatically without source metadata.

## 10. Installation & 11. Python Version and Architecture Requirements

### Why WSL2 Ubuntu ARM64 (Python 3.12) is Recommended for Windows 11 ARM64 Laptops

We evaluated all three runtime strategies on Windows 11 ARM64:

1. **Native Windows ARM64 Python (`win_arm64`):** Official TensorFlow PyPI wheels do **not** exist for native Windows ARM64. Additionally, Windows Application Control on this machine blocks unsigned compiled `.pyd` extensions (`pandas`, `scikit-learn`, `matplotlib`).
2. **Windows x64 Emulation (`win_amd64`):** While `win_amd64` TensorFlow wheels exist, Windows Application Control blocks compiled `.pyd` extensions (such as `pandas._libs.hashtable`) in Windows x64 virtual environments without weakening system security policies.
3. **WSL2 with Ubuntu 24.04 LTS ARM64 (`aarch64`, Python 3.12) [Selected]:**
   - Runs natively on ARM64 hardware inside the WSL2 Linux VM.
   - Linux `.so` shared libraries are not blocked by Windows PE Application Control / Smart App Control.
   - Official PyPI wheels for **Python 3.12 (`manylinux_2_17_aarch64` / `py3-none-any`)** are available for `tensorflow>=2.18.0,<2.20.0`, `numpy>=1.26.4,<2.2.0`, `pandas`, `scikit-learn`, `matplotlib`, `opencv-python-headless`, `pillow`, `PyYAML`, `streamlit`, and `pytest`.
   - Streamlit inside WSL2 is accessible directly from your Windows browser at `http://localhost:8501`.

See [docs/ENVIRONMENT_SETUP.md](docs/ENVIRONMENT_SETUP.md) for the complete architecture comparison.

## 12. Windows PowerShell Setup (WSL2 Bootstrap)

Run these commands in **Windows PowerShell** on your Windows 11 ARM64 laptop to install/verify WSL2 Ubuntu 24.04:

```powershell
wsl --list --verbose
# If Ubuntu-24.04 is not installed yet:
wsl --install -d Ubuntu-24.04
```

## 13. WSL2 Ubuntu ARM64 Setup & Verification (Recommended Runtime)

Open the **Ubuntu 24.04** terminal in WSL2 and run:

```bash
# 1. Install system packages
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3 python3-venv python3-pip libgl1 libglib2.0-0 git unzip

# 2. Verify ARM64 Linux and Python 3.12
uname -m
python3 --version

# 3. Copy or navigate to VisionInspect inside WSL2 for fast I/O
mkdir -p ~/projects
cp -r /mnt/c/Users/dhars/.gemini/antigravity/scratch/VisionInspect ~/projects/VisionInspect
cd ~/projects/VisionInspect

# 4. Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### Dependency & Import Verification (Inside WSL2 `.venv`)

```bash
pip check
python -c "
import platform, sys
print('Python:', sys.version.split()[0], '| Arch:', platform.machine())
import numpy, pandas, cv2, matplotlib, sklearn, PIL, yaml, sqlite3, streamlit, tensorflow
print('All imports succeeded! TensorFlow:', tensorflow.__version__)
"
pytest -v
```

## 14. Standard Linux Setup (x86_64 or aarch64)

On native Ubuntu/Debian Linux (Python 3.11 or 3.12):

```bash
sudo apt update && sudo apt install -y python3-venv libgl1 libglib2.0-0
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip check
pytest -v
```

## 15. Dependency Compatibility Explanation

- `tensorflow>=2.18.0,<2.20.0` is paired with `numpy>=1.26.4,<2.2.0` because TensorFlow 2.18–2.19 supports NumPy 2.0/2.1 while restricting NumPy 2.2+.
- `opencv-python-headless` avoids X11/GUI shared-library conflicts in headless Linux/WSL2 environments.
- Never mix `win_arm64` and `win_amd64` packages in the same virtual environment.

## 16. Training Instructions

Ensure `data/splits.csv` has been created first (`python scripts/prepare_dataset.py`). Inside your activated `.venv`:

```bash
# Model A: Custom CNN from scratch
python scripts/train_cnn.py
# Optional overrides:
# python scripts/train_cnn.py --epochs 25 --batch-size 32

# Model B: ResNet50 Transfer Learning (Stage 1: frozen backbone)
python scripts/train_resnet.py
```

## 17. Fine-Tuning Instructions

Run Stage-1 + Stage-2 fine-tuning (unfreezes the top 30 ResNet50 layers while keeping all `BatchNormalization` layers frozen for small-batch stability):

```bash
python scripts/train_resnet.py --fine-tune
# Optional: python scripts/train_resnet.py --fine-tune --fine-tune-epochs 10
```

> **Offline / Restricted Network Note:** If Keras cannot download ImageNet weights (`resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5`), `train_resnet.py` stops and reports the exact error instead of silently training from random initialization. You can pass `--weights-path path/to/weights.h5`.

## 18. Evaluation Instructions

Evaluate all trained models on the held-out `test` split:

```bash
python scripts/evaluate_models.py
```

Saved outputs in `results/`:
- `evaluation_summary.json` (Accuracy, Macro & Weighted Precision/Recall/F1, per-class metrics, classification report text)
- `confusion_matrix_cnn.png`, `confusion_matrix_resnet50.png` (and `confusion_matrix_resnet50_finetuned.png` if trained)
- `model_comparison.png` & `training_comparison.png`

## 19. Application Launch Instructions

The Streamlit application launches cleanly even before the dataset is installed or models are trained:

```bash
# Inside WSL2 (accessible from Windows browser at http://localhost:8501):
python -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

On native Linux/macOS/Windows desktops:
```bash
python -m streamlit run app.py
```

## 20. Grad-CAM Explanation

Grad-CAM computes gradients of the predicted class score with respect to the target convolutional layer (`last_conv` for Custom CNN, `conv5_block3_out` for ResNet50), global-average-pools the gradients over spatial dimensions to obtain channel weights, sums weighted feature maps, applies ReLU, normalizes to `[0, 1]`, and blends a JET colormap onto the original image.

**Limitations:** Grad-CAM visualizes regions with positive gradient correlation for the predicted class. It is **not** pixel-accurate defect segmentation and **not** proof that a prediction is correct.

## 21. Model Comparison

`evaluate_models.py` reports **Macro-averaged** metrics (equal weight across all 6 defect classes) alongside **Weighted-averaged** metrics (weighted by test support) and overall Accuracy. All figures shown on the **Model Evaluation** page are loaded exclusively from `results/evaluation_summary.json`.

## 22. SQLite Database Details

- Database file: `data/visioninspect.db` (table `inspections`).
- Stores timestamp, filename, image dimensions, model name, predicted class, confidence, JSON class probabilities, inspection summary, and Grad-CAM metadata.
- **Privacy behavior:** By default (`save_uploaded_images: false` in `config/config.yaml`), uploaded images are processed strictly in memory and are never saved to disk.

## 23. Report Generation

Export reports directly from the **Image Inspection** page or via CLI:

```bash
python scripts/generate_sample_report.py --image path/to/sample.bmp --model resnet50
```

Generates structured **PDF** (with original image, Grad-CAM overlay, probability chart, summary, and experimental disclaimer), **CSV**, and **JSON** files.

## 24. Troubleshooting

- **`An Application Control policy has blocked this file` on Windows:** Do not disable Windows security policies; run VisionInspect inside **WSL2 Ubuntu ARM64** (Section 13).
- **`TensorFlow unavailable` on Windows ARM64:** Native `win_arm64` TensorFlow wheels do not exist; use WSL2 Ubuntu ARM64 (`aarch64`).
- **`No trained models found` in Streamlit:** Run `prepare_dataset.py`, `train_cnn.py`, and `train_resnet.py`.
- **`ResNet50 weights download failed`:** Download the Keras ImageNet `notop` `.h5` file manually and pass `--weights-path`.

## 25. Limitations

- Experimental prototype trained on 200×200 NEU steel strip patches; performance on external lighting/camera setups requires domain validation.
- Public NEU releases lack coil/strip IDs, so near-duplicate adjacent crops cannot be grouped automatically.
- Grad-CAM offers coarse spatial attention rather than bounding boxes or pixel segmentation.
- *Disclaimer:* This system is an experimental machine learning inspection tool and is not a certified industrial quality-control system. Predictions should be reviewed by qualified personnel.

## 26. Future Improvements

- Add object detection / segmentation (e.g., YOLOv8 or Mask R-CNN) using NEU-DET bounding-box annotations.
- Add temperature scaling / probability calibration for out-of-distribution rejection.
- Export quantized TFLite / ONNX models for native Windows ARM64 edge inference.
- Add batch folder inspection and PDF batch summary export.

## 27. GitHub Setup, Screenshots & Publishing

### Suggested Repository Metadata
- **Repository Name:** `VisionInspect-Steel-Defect-Detection`
- **Description:** `End-to-end industrial steel surface defect classification using Custom CNN & ResNet50 transfer learning, Grad-CAM explainability, SQLite audit logging, and Streamlit reporting.`
- **Topics:** `computer-vision`, `deep-learning`, `tensorflow`, `keras`, `resnet50`, `grad-cam`, `streamlit`, `surface-defect-detection`, `industrial-ai`, `sqlite`

### Screenshots (Capture Locally After Training)
Do not commit fabricated screenshots. After training models locally and running `streamlit run app.py`:
1. Capture screenshots of **Dashboard**, **Image Inspection (with Grad-CAM)**, **Model Evaluation**, and **Dataset Explorer**.
2. Save them in `docs/screenshots/` (e.g., `dashboard.png`, `image_inspection_gradcam.png`, `model_evaluation.png`).
3. Add them here with Markdown image syntax:
   ```markdown
   ![Image Inspection with Grad-CAM](docs/screenshots/image_inspection_gradcam.png)
   ```

### Publishing to GitHub (PowerShell or Bash)
```bash
git init
git add .
git commit -m "Initial commit: VisionInspect industrial surface defect detection"
git branch -M main
git remote add origin https://github.com/<your-username>/VisionInspect-Steel-Defect-Detection.git
git push -u origin main
```
