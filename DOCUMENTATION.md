# Complete Project Documentation: UrbanCD
## Urban Change Detection System with Siamese Multiscale ResNet-18 & Generative AI Analysis

---

## 1. Project Overview
**UrbanCD** is a high-performance deep learning system designed for detecting architectural and structural changes in bi-temporal satellite imagery. It utilizes a **Siamese Neural Network** with a ResNet-18 backbone and an attention-based multiscale feature fusion strategy. 

Beyond pixel-level segmentation, the system integrates **Multimodal LLM (Gemini 2.5 Flash)** to provide semantic, natural language descriptions of the detected changes, making it a comprehensive tool for urban planning, environmental monitoring, and encroachment detection.

### Key Capabilities
*   **Dual-Image Inference**: Compares two satellite images ("Before" and "After") to isolate structural alterations.
*   **Attention-Driven Fusion**: Uses **CBAM (Convolutional Block Attention Module)** to distinguish between actual changes (new buildings, roads) and environmental noise (shadows, lighting, seasonality).
*   **Semantic Reporting**: Generates a professional geographical analysis report using AI, quantifying land use transformation and ecological impact.
*   **Real-Time Optimization**: Configured to run locally on mid-range hardware (NVIDIA RTX 3050 - 4GB VRAM) using Mixed Precision (AMP).

---

## 2. Technical Architecture

### 2.1 Model Architecture (Siamese Multiscale ResNet)
The model follows a hierarchical encoder-decoder structure specialized for change detection:
1.  **Siamese Encoder (`encoder.py`)**: Two identical ResNet-18 backbones with shared weights. Each takes one temporal image and extracts features at four spatial scales.
2.  **Multiscale Fusion (`multiscale_fusion.py`)**: 
    *   Calculates absolute difference maps at every spatial resolution.
    *   Applies **CBAM (Channel and Spatial Attention)** to each difference map to weigh highly relevant features.
    *   Aggregates these multiscale cues to capture both granular (houses) and large-scale (warehouses/roads) changes.
3.  **Refined Decoder (`decoder.py`)**: A progressive upsampling network with skip connections from the encoder to recover spatial resolution and produce a high-fidelity binary change mask.
4.  **Full Model (`change_detector.py`)**: Wraps the components into a single `ChangeDetector` class.

### 2.2 Generative AI Integration
The backend (`app.py`) leverages the **Google Gemini 2.5 Flash** API:
*   Sends the "Before" image, "After" image, and the generated "Change Map" to the cloud.
*   The model acts as a "Geographic Analyst," using the percentage of changed pixels calculated by the PyTorch model to ground its textual analysis.
*   Produces a human-readable paragraph describing the **nature** of the change (e.g., suburbanization, forest encroachment, industrial development).

---

## 3. Tech Stack & Dependencies

*   **Framework**: PyTorch 2.0+ (Core Deep Learning)
*   **Backbone**: ResNet-18 (Pretrained on ImageNet)
*   **Web Layer**: Flask (REST API & Frontend Hosting)
*   **Generative SDK**: `google-generativeai` (Gemini Integration)
*   **Image Processing**: OpenCV, Albumentations (Augmentation), PIL, NumPy
*   **Optimization**: `torch.cuda.amp` (Automatic Mixed Precision), Gradient Accumulation
*   **Frontend**: Vanilla JavaScript (ES6), HTML5, CSS3 (Modern Dark-Mode UI)

---

## 4. Installation & Setup

### 4.1 Prerequisites
*   Python 3.10 or higher
*   NVIDIA GPU (Recommended 4GB+ VRAM) with CUDA installed

### 4.2 Steps
1.  **Clone/Open Project**: Navigate to the root directory.
2.  **Create Virtual Environment**:
    ```bash
    python -m venv venv
    .\venv\Scripts\Activate.ps1
    ```
3.  **Install Requirements**:
    ```bash
    pip install -r requirements.txt
    ```
4.  **Configure Environment**: 
    Create a `.env` file in the root directory and add your Gemini API Key:
    ```env
    GEMINI_API_KEY=your_actual_api_key_here
    ```

---

## 5. Usage Guide

### 5.1 Running the Web Application
The web interface is the primary way to interact with the model.
```bash
cd webapp
python app.py
```
*   **Access**: Open `http://localhost:5000` in your browser.
*   **Usage**:
    1.  Drag & Drop the "Before" satellite image.
    2.  Drag & Drop the "After" satellite image.
    3.  Adjust the **Detection Threshold** (Default 0.50).
    4.  Click **Detect Changes**.
    5.  The system will display the Change Map, Heatmap, Overlay, Statistics, and the **AI Contextual Report**.

### 5.2 Training the Model
To re-train on the LEVIR-CD dataset or a custom dataset:
```bash
python train.py
```
*   **Config**: Edit `config.py` to change batch size, learning rate, or number of epochs.
*   **Monitoring**: Training logs are saved in the `runs/` folder and can be viewed via TensorBoard.

### 5.3 Performance Evaluation
To run full metrics (F1, IoU, Recall, Precision) on the test set:
```bash
python evaluate.py
```

---

## 6. Directory Structure
```text
/Mini Project
├── checkpoints/          # Saved model weights (.pth files)
├── data/                 # Dataset storage (LEVIR-CD+)
├── models/               # PyTorch architecture components
│   ├── encoder.py        # Siamese ResNet-18 trunk
│   ├── decoder.py        # Upsampling & segmentation layer
│   └── multiscale_fusion.py # CBAM & difference logic
├── utils/                # Helper modules
│   ├── dataset.py        # LEVIR-CD Dataset loader
│   ├── losses.py         # Hybrid BCE + Dice Loss
│   ├── metrics.py        # F1, IoU, Precision, Recall tracking
│   ├── transforms.py     # Albumentations augmentation pipelines
│   └── visualization.py  # Results plotting & overlay generation
├── webapp/               # Flask Application
│   ├── app.py            # Backend logic & Gemini API bridge
│   ├── templates/        # HTML (index.html)
│   └── static/           # CSS, JS, and result/upload folders
├── config.py             # Global hyperparameters & settings
├── train.py              # Main training script
├── evaluate.py           # Evaluation script
├── predict.py            # CLI inference script
└── PRD.md                # Project Requirements Document
```

---

## 7. Model Performance Characteristics (v1.0)
*   **Input Resolution**: Supports native 1024x1024 or 256x256 imagery.
*   **Inference Speed**: ~2.5 seconds on RTX 3050.
*   **F1 Score**: Typical convergence between **0.75 and 0.82** on LEVIR-CD benchmark.
*   **Noise Robustness**: High (due to CBAM filtering temporal lighting artifacts).

---

## 8. Troubleshooting
*   **"OOM" (Out of Memory)**: Decrease `BATCH_SIZE` or `GRADIENT_ACCUMULATION_STEPS` in `config.py`.
*   **AI Report Failed**: Ensure your `GEMINI_API_KEY` is valid and you have an active internet connection.
*   **Web App 404/500**: Check that the model path in `app.py` points to an existing `checkpoints/best_model.pth`.

---
**Documentation compiled for Mini Project Completion (April 2026).**
