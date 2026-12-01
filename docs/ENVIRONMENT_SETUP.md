# VisionInspect — Environment Architecture & Setup Guide

This guide explains **which Python runtime works reliably on Windows 11 ARM64 laptops** (such as Snapdragon X / ARM64 devices), documents the exact compatibility evaluation performed on your hardware, and gives copy-paste setup, verification, and troubleshooting commands.

---

## 1. Architecture Evaluation (Windows 11 ARM64 Laptop)

On a Windows 11 ARM64 system with **Windows Application Control / Smart App Control** active, three runtime options exist:

### Option A — WSL2 with Ubuntu 24.04 LTS ARM64 (`aarch64`, Python 3.12) **[RECOMMENDED]**
- **How it works:** WSL2 runs a real Linux ARM64 (`aarch64`) kernel inside a lightweight virtual machine on your ARM64 CPU (no x86/x64 instruction emulation).
- **TensorFlow availability:** Official TensorFlow 2.18–2.19 wheels on PyPI ship `cp312-manylinux_2_17_aarch64` Linux ARM64 builds.
- **Full stack availability:** `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `opencv-python-headless`, `pillow`, `PyYAML`, `streamlit`, and `pytest` all have official `manylinux_2_17_aarch64` or universal `py3-none-any` wheels on PyPI for Python 3.12.
- **Windows Application Control compatibility:** Linux `.so` shared libraries run inside the WSL2 Linux kernel VM and are **not** blocked by Windows PE Application Control / Smart App Control. No Windows security policies need to be weakened or disabled.
- **Browser access:** When you run Streamlit inside WSL2, `http://localhost:8501` opens directly in Microsoft Edge / Chrome on Windows.

### Option B — Windows x64 Emulation (`AMD64` Python on Windows) **[BLOCKED ON THIS LAPTOP]**
- Although `win_amd64` TensorFlow wheels exist on PyPI for Python 3.11–3.13, **Windows Application Control** on this machine blocks unsigned compiled `.pyd` C-extensions (including `pandas._libs.hashtable`) in Windows virtual environments.
- Reinstalling Pandas or changing Python minor versions on the Windows host does **not** bypass Windows Application Control, and disabling security policies is not recommended.

### Option C — Native Windows ARM64 Python (`win_arm64`) **[UNSUPPORTED FOR TENSORFLOW]**
- Official TensorFlow PyPI packages do **not** provide native `win_arm64` wheels (`pip install tensorflow` fails).
- Direct local verification on `Python312-arm64` also confirmed that Windows Application Control blocks compiled `.pyd` extensions for `pandas` (`hashtable`), `scikit-learn` (`_decomp_update`), and `matplotlib` (`_cext`) with:
  `ImportError: DLL load failed while importing ...: An Application Control policy has blocked this file.`

### Decision
**Use Option A (WSL2 Ubuntu 24.04 LTS ARM64 with Python 3.12)** as the primary, fully supported runtime for training, evaluation, Grad-CAM, testing, and running the Streamlit app.

---

## 2. Recommended Python Version & Dependency Stack

- **OS:** Ubuntu 24.04 LTS (ARM64 / `aarch64`) inside WSL2
- **Python:** **Python 3.12** (`python3.12` + `python3.12-venv`, default on Ubuntu 24.04 LTS)
- **Compatible dependency ranges (`requirements.txt`):**
  - `tensorflow>=2.18.0,<2.20.0`
  - `numpy>=1.26.4,<2.2.0` *(required upper bound `<2.2.0` for TensorFlow 2.18–2.19)*
  - `pandas>=2.2.0,<3.0.0`
  - `scikit-learn>=1.5.0,<2.0.0`
  - `matplotlib>=3.8.0,<4.0.0`
  - `opencv-python-headless>=4.9.0,<5.0.0`
  - `pillow>=10.2.0,<12.0.0`
  - `PyYAML>=6.0.1,<7.0.0`
  - `streamlit>=1.36.0,<2.0.0`
  - `pytest>=8.0.0,<9.0.0`

---

## 3. Step-by-Step WSL2 Ubuntu ARM64 Setup

### Step 1: Install or Verify WSL2 (Windows PowerShell)
Run in **Windows PowerShell** (not inside WSL):

```powershell
# Check existing WSL distributions
wsl --list --verbose

# If Ubuntu-24.04 is not installed yet:
wsl --install -d Ubuntu-24.04
```

Restart if prompted, then launch **Ubuntu 24.04** from the Start Menu and create your Linux username and password.

### Step 2: Install Ubuntu System Packages (Inside WSL2 Ubuntu Terminal)
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3 python3-venv python3-pip libgl1 libglib2.0-0 git unzip
```

Confirm architecture and Python version:
```bash
uname -m
# Expected: aarch64
python3 --version
# Expected: Python 3.12.x
```

### Step 3: Navigate to Project Directory & Create Virtual Environment (Inside WSL2)
If you placed `VisionInspect` on your Windows drive (e.g., `C:\Users\dhars\Projects\VisionInspect`), access it via `/mnt/c/...` — or better for fast disk I/O during training, copy/extract it inside your Linux home directory (`~/projects/VisionInspect`):

```bash
mkdir -p ~/projects
# Example if copying from Windows Downloads or scratch folder:
cp -r /mnt/c/Users/dhars/.gemini/antigravity/scratch/VisionInspect ~/projects/VisionInspect
cd ~/projects/VisionInspect

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

---

## 4. Dependency & Import Verification Commands (Inside WSL2 `.venv`)

Run these exact checks after `pip install -r requirements.txt`:

### Dependency conflict check
```bash
pip check
```
Expected: `No broken requirements found.`

### Architecture and full library import verification
```bash
python -c "
import platform, sys
print('Python:', sys.version.split()[0], '| Arch:', platform.machine())
import numpy as np
import pandas as pd
import cv2
import matplotlib
import sklearn
import PIL
import yaml
import sqlite3
import streamlit as st
import tensorflow as tf
print('NumPy     :', np.__version__)
print('Pandas    :', pd.__version__)
print('OpenCV    :', cv2.__version__)
print('Matplotlib:', matplotlib.__version__)
print('Scikit    :', sklearn.__version__)
print('Streamlit :', st.__version__)
print('TensorFlow:', tf.__version__)
"
```

### Run the automated test suite
```bash
pytest -v
```

### Launch Streamlit and open in Windows browser
```bash
python -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```
Then open **http://localhost:8501** in Microsoft Edge or Chrome on Windows.

---

## 5. Troubleshooting

### `wsl` fails with virtualization disabled
Enable **Virtual Machine Platform** and **Windows Subsystem for Linux** in Windows Features (or BIOS/UEFI SVM/virtualization), then run `wsl --update` in an elevated PowerShell prompt.

### `pip install tensorflow` fails or runs out of disk/RAM
1. Confirm you are inside WSL2 (`uname -m` prints `aarch64`) and using Python 3.12 (`python --version`), **not** Python 3.13/3.14.
2. Add `--no-cache-dir` if WSL disk space is tight: `pip install --no-cache-dir -r requirements.txt`.

### `libGL.so.1` error when importing `cv2`
We use `opencv-python-headless`, which avoids GUI X11 dependencies, and `sudo apt install -y libgl1 libglib2.0-0` installs the remaining shared libraries if needed.

### `http://localhost:8501` does not load in Windows browser
Start Streamlit with `--server.address 0.0.0.0 --server.port 8501` inside WSL2, and verify no Windows firewall rule is blocking local port `8501`.

### ResNet50 ImageNet weights fail to download in restricted network
Download `resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5` from the official Keras releases cache on another network, place it inside `models/`, and pass:
```bash
python scripts/train_resnet.py --weights-path models/resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5
```
