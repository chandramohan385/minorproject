# Urban Change Detection System Using Deep Multiscale Networks

<div align="center">

🛰️ **A deep learning system for detecting urban changes from bi-temporal satellite imagery**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0+-green.svg)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**[Try the live demo](https://urban-change-detection.streamlit.app/)**

</div>

---

## 📋 Overview

This project implements a **Deep Multiscale Change Detection Network** that analyzes pairs of satellite images taken at different times to identify urban changes such as:
- 🏗️ New building construction
- 🏚️ Building demolition
- 🛣️ Road changes
- 🏙️ Urban expansion

### Architecture

```
Image A (Before) ──► Siamese Encoder ──► Multi-scale Features A ──┐
                     (ResNet-18)          (4 scales: 64→512ch)     ├─► Difference + CBAM Attention ──► FPN Fusion ──► Decoder ──► Change Map
Image B (After) ──► Siamese Encoder ──► Multi-scale Features B ──┘
                     (Shared Weights)                                                                  + Skip Connections
```

**Key Features:**
- **Siamese ResNet-18 Encoder** — Weight-shared dual encoders for consistent feature extraction
- **4-Scale Feature Pyramid** — Captures changes from small buildings to large urban areas
- **CBAM Attention** — Channel + Spatial attention suppresses noise (shadows, illumination)
- **FPN-style Fusion** — Top-down cross-scale feature aggregation
- **Deep Supervision** — Auxiliary losses at intermediate decoder stages
- **Mixed Precision Training** — Optimized for RTX 3050 (4GB VRAM)

---

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Clone or navigate to the project directory
cd "Mini Project"

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Dataset

```bash
# Option A: Automatic download (from Google Drive)
python download_dataset.py

# Option B: Create a sample dataset for testing
python download_dataset.py --sample

# Option C: Manual download
# Visit: https://justchenhao.github.io/LEVIR/
# Extract to: data/LEVIR-CD/
```

### 3. Train the Model

```bash
# Train with default config (optimized for RTX 3050)
python train.py

# Train with custom settings
python train.py --epochs 50 --batch_size 4 --lr 1e-4

# Resume training from checkpoint
python train.py --resume checkpoints/latest.pth
```

### 4. Evaluate

```bash
# Evaluate on test set
python evaluate.py

# Evaluate with specific checkpoint
python evaluate.py --checkpoint checkpoints/best_model.pth --save_all
```

### 5. Run Inference

```bash
# Predict changes between two images
python predict.py --img_a path/to/before.png --img_b path/to/after.png

# With overlay visualization
python predict.py --img_a before.png --img_b after.png --overlay
```

### 6. Web Interface

```bash
# Start the web application
cd webapp
python app.py

# Open http://localhost:5000 in your browser
```

### 7. Streamlit Demo

`streamlit_demo/` is a small demo that runs on Streamlit Community Cloud. The trained weights are included, stored as 16-bit to keep the file small. It works through 256×256 tiles to keep memory use low.

```bash
pip install -r streamlit_demo/requirements.txt
streamlit run streamlit_demo/app.py
```

### 8. Hugging Face Demo

`huggingface/` holds a Gradio version of the demo for Hugging Face Spaces. It needs `checkpoints/best_model.pth`.

```bash
pip install huggingface_hub
hf auth login
python huggingface/deploy.py
```

---

## 📁 Project Structure

```
Mini Project/
├── config.py                  # Hyperparameters & settings
├── train.py                   # Training script
├── evaluate.py                # Evaluation script
├── predict.py                 # Single-pair inference
├── download_dataset.py        # Dataset downloader
├── requirements.txt           # Python dependencies
│
├── models/                    # Neural network architecture
│   ├── encoder.py             # Siamese ResNet-18 encoder
│   ├── multiscale_fusion.py   # Difference + Attention + FPN fusion
│   ├── decoder.py             # Progressive decoder with skip connections
│   └── change_detector.py     # Full model assembly
│
├── utils/                     # Utility functions
│   ├── dataset.py             # LEVIR-CD dataset loader
│   ├── transforms.py          # Data augmentation (albumentations)
│   ├── losses.py              # BCE + Dice + Focal losses
│   ├── metrics.py             # F1, IoU, Precision, Recall, Kappa
│   └── visualization.py       # Change map visualization
│
├── streamlit_demo/            # Streamlit demo with the trained weights
├── huggingface/               # Gradio demo and deploy script for Hugging Face Spaces
├── webapp/                    # Flask web interface
│   ├── app.py                 # Flask backend
│   ├── templates/index.html   # Web UI
│   └── static/                # CSS, JS, uploads, results
│
├── data/LEVIR-CD/             # Dataset (download separately)
├── checkpoints/               # Saved model weights
├── results/                   # Training results & visualizations
└── runs/                      # TensorBoard logs
```

---

## ⚙️ Configuration

All settings are in `config.py`. Key parameters (optimized for **RTX 3050 4GB**):

| Parameter | Value | Description |
|-----------|-------|-------------|
| Batch Size | 4 | Conservative for 4GB VRAM |
| Image Size | 256×256 | Patches from 1024×1024 images |
| Learning Rate | 1e-4 | AdamW optimizer |
| Epochs | 100 | With early stopping (patience=15) |
| AMP | Enabled | Mixed precision training |
| Grad Accumulation | 2 | Effective batch size = 8 |
| Loss | BCE + Dice | Combined hybrid loss |
| Backbone | ResNet-18 | Pretrained on ImageNet |

---

## 🎯 Results

`python evaluate.py` with the best checkpoint (epoch 99) on the 348 held-out LEVIR-CD+ test pairs, using the centre 256×256 crop of each image:

| Split | F1 | IoU | Precision | Recall |
|-------|----|-----|-----------|--------|
| **Test** | **0.709** | **0.550** | 0.691 | 0.728 |
| Validation | 0.791 | 0.654 | 0.819 | 0.765 |

The checkpoint was chosen by validation F1, so the test score is the fairer estimate. Overall pixel accuracy is 97.6%, but only about 4% of the pixels are changed, so F1 and IoU are more meaningful.

Raw numbers: [`test_metrics.json`](results/evaluation/test_metrics.json). Sample predictions: [`test_predictions/`](results/evaluation/test_predictions).

---

## 📊 Metrics

The system evaluates using these metrics:

| Metric | Description |
|--------|-------------|
| **F1 Score** | Harmonic mean of Precision & Recall |
| **IoU** | Intersection over Union (Jaccard Index) |
| **Precision** | Correct change predictions / Total predicted changes |
| **Recall** | Detected changes / Total actual changes |
| **OA** | Overall pixel accuracy |
| **Kappa** | Cohen's Kappa coefficient |

---

## 📊 TensorBoard

Monitor training progress in real-time:

```bash
tensorboard --logdir runs/
```

Open `http://localhost:6006` to view loss curves, metrics, and sample predictions.

---

## 🌐 Web Interface

The Flask web interface provides:
- **Drag & Drop Upload** — Upload before/after satellite images
- **Interactive Threshold** — Adjust detection sensitivity
- **5 Result Views** — Original images, change map, probability heatmap, overlay
- **Change Statistics** — Pixel counts, change ratio, probability distribution

---

## 📝 Dataset: LEVIR-CD

- **637 image pairs** (1024×1024 pixels)
- **High-resolution** satellite imagery
- **Binary labels** for building changes
- **Split**: 445 train / 64 val / 128 test
- **Source**: [LEVIR-CD](https://justchenhao.github.io/LEVIR/)

---

## 📄 License

This project is for educational and research purposes.

## 🙏 Acknowledgments

- LEVIR-CD Dataset: Chen & Shi (2020)
- ResNet: He et al. (2016)
- CBAM: Woo et al. (2018)
- FPN: Lin et al. (2017)
