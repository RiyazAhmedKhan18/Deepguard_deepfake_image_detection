# DeepGuard — AI-Powered Deepfake Detection

A deep learning-based deepfake face detection system built with MobileNetV2 and deployed via a Streamlit web interface.

---

## Overview

DeepGuard classifies facial images as **Real** or **Fake** using a fine-tuned MobileNetV2 model trained on the [Real and Fake Face Detection dataset](https://www.kaggle.com/datasets/ciplab/real-and-fake-face-detection). The app provides an intuitive drag-and-drop UI with confidence scoring.

---

## Project Structure

```
├── train.py              # Model training script (MobileNetV2 + custom head)
├── predict.py            # Standalone image prediction script
├── from_keras.py         # Teachable Machine / Keras export inference script
├── app.py                # Streamlit web application (DeepGuard UI)
├── deepfake_detection_model.h5   # Trained model (generated after training)
└── real_and_fake_face_detection/ # Dataset directory
    └── real_and_fake_face/
        ├── training_real/
        └── training_fake/
```

---

## Model Architecture

- **Base model:** MobileNetV2 (pretrained on ImageNet, frozen during training)
- **Custom head:**
  - `GlobalAveragePooling2D`
  - `Dense(512, ReLU)` → `BatchNormalization` → `Dropout(0.3)`
  - `Dense(128, ReLU)` → `Dropout(0.1)`
  - `Dense(2, Softmax)` — output: `[Fake, Real]`
- **Input size:** 96 × 96 × 3
- **Loss:** Sparse Categorical Crossentropy
- **Optimizer:** Adam with learning rate scheduling

---

## Setup & Installation

### Prerequisites

- Python 3.8+
- TensorFlow 2.x
- OpenCV

### Install Dependencies

```bash
pip install tensorflow opencv-python streamlit numpy pillow matplotlib tqdm
```

---

## Usage

### 1. Train the Model

```bash
python train.py
```

Trains for 20 epochs with a custom LR scheduler and saves the model as `deepfake_detection_model.h5`. Training/validation accuracy and loss curves are plotted at the end.

### 2. Run Single Image Prediction

```bash
python predict.py
```

Edit the `image_path` variable in `predict.py` to point to your image. Outputs either `Real` or `Fake`.

### 3. Launch the Web App

```bash
streamlit run app.py
```

Opens the **DeepGuard** interface in your browser. Upload a JPG/JPEG/PNG image and get an instant prediction with confidence score.

> **Note:** If `deepfake_detection_model.h5` is not found, the app runs in **simulation mode** with random predictions.

---

## Training Details

| Parameter        | Value                     |
|------------------|---------------------------|
| Input resolution | 96 × 96                   |
| Batch size       | 32                        |
| Epochs           | 20                        |
| Validation split | 20%                       |
| Augmentation     | Horizontal flip, rescale  |
| LR Schedule      | 0.001 → 0.0001 → 0.00001 |

---

## Files at a Glance

| File           | Purpose                                                                 |
|----------------|-------------------------------------------------------------------------|
| `train.py`     | Full training pipeline: data loading, augmentation, model build, fit, save |
| `predict.py`   | Loads saved `.h5` model and predicts a single image from disk          |
| `from_keras.py`| Inference script for models exported from Google Teachable Machine     |
| `app.py`       | Streamlit frontend with custom CSS, file uploader, and result display  |

---

## Output

- Prediction label: **Real** or **Fake**
- Confidence score (e.g., `97.4%`)
- Color-coded result card (green for Real, red for Fake)

---

## Limitations

- Trained on a single dataset; may not generalize to all deepfake types (e.g., video-based, GAN-generated at high resolution)
- Input is resized to 96×96, which may lose fine-grained artifacts in high-res images
- Binary classification only (Real vs Fake); no localization of manipulated regions

---

## Future Improvements

- Upgrade to a more powerful backbone (e.g., EfficientNet, GenConViT)
- Train on larger benchmarks (DFDC, FaceForensics++)
- Add Grad-CAM visualizations to highlight suspicious regions
- Support video frame-by-frame analysis

---

## License

This project is for educational and research purposes.