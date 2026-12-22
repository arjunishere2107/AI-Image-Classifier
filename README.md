# AI Image Classifier using TensorFlow

A deep learning image classification application built using TensorFlow, MobileNetV2, and OpenCV.

## Features

- Classifies images into 1,000 ImageNet categories.
- Uses pretrained MobileNetV2.
- Displays the top 5 predictions with confidence scores.
- Preprocesses images using OpenCV.
- Supports CPU inference and TensorFlow GPU environments.

## Tech Stack

- Python
- TensorFlow / Keras
- MobileNetV2
- OpenCV
- NumPy

## Project Structure

```text
AI-Image-Classifier/
├── sample_images/
│   └── cat.jpg
├── src/
│   └── predict.py
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone YOUR_REPOSITORY_URL
cd AI-Image-Classifier

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

## Usage

```bash
python src/predict.py sample_images/cat.jpg
```

For CPU-only inference:

```bash
CUDA_VISIBLE_DEVICES=-1 python src/predict.py sample_images/cat.jpg
```

## Model

MobileNetV2 pretrained on ImageNet is used for image classification.

The model returns the top five predicted ImageNet classes and their confidence scores.

## Learning Outcomes

- Understanding pretrained CNN architectures.
- Applying transfer learning for image classification.
- Image preprocessing using OpenCV.
- Model inference using TensorFlow.
- Working with confidence scores.

## Author

Arjun Bhardwaj
