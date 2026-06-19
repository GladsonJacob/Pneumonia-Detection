# 🫁 Pneumonia Detection using Deep Learning

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](#)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00.svg)](#)
[![Keras](https://img.shields.io/badge/Keras-API-D00000.svg)](#)

An automated medical image classification tool that detects pneumonia from chest X-ray scans. Built using a fine-tuned MobileNetV2 architecture in TensorFlow/Keras, this project leverages deep transfer learning and real-time data augmentation to achieve highly accurate binary classification with minimal computational overhead.

---

## ⚡ Core Architecture

* **Transfer Learning:** Utilizes a pre-trained **MobileNetV2** backbone (trained on ImageNet) to extract high-level medical features.
* **Custom Classification Head:** Includes `GlobalAveragePooling2D`, aggressive `Dropout (0.3)` for regularization, and dense layers for binary classification (Pneumonia vs. Normal).
* **Data Augmentation:** Implements real-time image manipulation (rotation, zooming, shifting, flipping) via `ImageDataGenerator` to prevent model overfitting.
* **Smart Callbacks:** Uses `EarlyStopping` and `ModelCheckpoint` to automatically save the best-performing weights (`best_model.keras`).

---

## 📂 Project Structure

**Note:** The medical dataset and saved model files (`*.h5`, `*.keras`, `*.zip`) are intentionally ignored via `.gitignore` due to size constraints. To run this project locally, you must recreate the following folder structure:

    Pneumonia-Detection/
    │
    ├── pneumonia_detection.py   # Main training and prediction script
    ├── .gitignore               # Git tracking rules
    │
    ├── data/                    # (Ignored in Git) Place your dataset here
    │   ├── train/               # Training images (subfolders for Normal/Pneumonia)
    │   └── test/                # Testing/Validation images
    │
    └── my_images/               # (Ignored in Git) Put your own X-rays here to test the model

---

## 🚀 Quick Start

### 1. Clone the Repository
    git clone https://github.com/GladsonJacob/Pneumonia-Detection.git
    cd Pneumonia-Detection

### 2. Install Dependencies
Ensure you have Python installed, then set up your virtual environment and install the required libraries:

    pip install tensorflow numpy matplotlib scikit-learn seaborn

### 3. Prepare the Data
1. Download a chest X-ray dataset (e.g., from Kaggle).
2. Extract the folders into the `data/train` and `data/test` directories.
3. Place any custom X-ray images you want the model to diagnose directly into the `my_images` folder.

### 4. Run the Pipeline
Execute the Python script to train the model, evaluate its accuracy, and run predictions on your custom images.

    python pneumonia_detection.py

---

## 📊 Evaluation & Outputs

When the script finishes training, it will automatically generate:
1. **Accuracy & Loss Metrics:** Printed directly to the console.
2. **Confusion Matrix:** A Seaborn heatmap showing true positives, false positives, true negatives, and false negatives.
3. **Classification Report:** Detailed precision, recall, and F1-scores.
4. **Visual Predictions:** Matplotlib windows will pop up showing the images from your `my_images` folder overlayed with the model's prediction (e.g., "Prediction: Pneumonia").
