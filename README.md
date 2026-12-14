<div align="center">

# 🌿 Edge AI Plant Leaf Disease Classifier

**Two-Model Computer Vision Pipeline Quantized to TensorFlow Lite for Real-Time Raspberry Pi Inference**

[![Platform](https://img.shields.io/badge/Platform-Raspberry%20Pi%20%7C%20PC-0D1117?style=for-the-badge&logo=raspberrypi&logoColor=C51A4A)](https://github.com/LokeshBhavani/Plant-Health)
[![Framework](https://img.shields.io/badge/Framework-TensorFlow%20%7C%20TFLite-0D1117?style=for-the-badge&logo=tensorflow&logoColor=FF6F00)](./general_plant_model.tflite)
[![Vision](https://img.shields.io/badge/Vision-OpenCV-0D1117?style=for-the-badge&logo=opencv&logoColor=00FFFF)](./webcam_detector.py)
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-99.03%25%20(38%20Classes)-00FFFF?style=for-the-badge)](#performance--metrics)

</div>

---

### 📌 Overview

An offline **Edge AI plant pathology diagnostic system** trained on **17,572 leaf images across 38 crop and disease classes**, achieving **99.03% verified test accuracy**. Built for low-latency deployment on **Raspberry Pi** hardware, the pipeline converts the trained Keras network into a compact **2.47 MB TensorFlow Lite (`.tflite`)** model and pairs it with real-time OpenCV frame quality filtering to eliminate blurry or ambiguous webcam captures in field conditions.

---

### ✨ Key Features

* **Two-Stage Transfer Learning Architecture:** Fine-tuned deep convolutional backbone (`train_model_v3.py`) trained across 38 healthy and diseased plant leaf categories with class-balanced evaluation.
* **Laplacian Blur Rejection:** Computes real-time variance of the Laplacian operator on incoming webcam frames to automatically discard out-of-focus or motion-blurred images before inference.
* **12% Confidence Margin Filtering:** Compares top-1 and top-2 softmax probabilities using calibrated thresholds (`general_plant_model_calibration.json`) to suppress false positives on non-leaf backgrounds.
* **Edge-Optimized TFLite Runtime:** Compressed from `24.4 MB` (`.keras`) down to `2.47 MB` (`.tflite`) for smooth, offline real-time inference on Raspberry Pi without cloud connectivity.

---

### 📊 Performance & Metrics

| Metric | Value | Artifact / Source |
| :--- | :--- | :--- |
| **Verified Test Accuracy** | **99.03%** | `general_plant_model_test_report.json` |
| **Total Dataset Size** | **17,572 Images** | 38 Crop & Disease Classes |
| **Full Model Size** | **24.4 MB** | `general_plant_model.keras` |
| **Quantized Edge Model** | **2.47 MB** | `general_plant_model.tflite` |
| **False-Positive Guardrails** | **Laplacian Blur Filter + 12% Margin** | `webcam_detector.py` & `general_plant_model_calibration.json` |

---

### 🚀 Getting Started

#### 1. Clone & Install Dependencies
```bash
git clone [https://github.com/LokeshBhavani/Plant-Health.git](https://github.com/LokeshBhavani/Plant-Health.git)
cd Plant-Health
pip install -r requirements.txt
