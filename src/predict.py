
import tensorflow as tf
import numpy as np
import cv2
import sys

from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)

# Load pretrained ImageNet model
print("Loading MobileNetV2...")
model = MobileNetV2(weights="imagenet")

def predict_image(image_path):
    # Read image
    image = cv2.imread(image_path)

    if image is None:
        print("Error: Could not read image.")
        return

    # OpenCV BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize for MobileNetV2
    image = cv2.resize(image, (224, 224))

    # Prepare input
    image = np.expand_dims(image.astype(np.float32), axis=0)
    image = preprocess_input(image)

    # Predict
    predictions = model.predict(image, verbose=0)

    # Decode top 5 predictions
    results = decode_predictions(predictions, top=5)[0]

    print("\nIMAGE CLASSIFICATION RESULTS")
    print("-" * 40)

    for _, label, confidence in results:
        print(f"{label.replace('_', ' ').title():25} {confidence * 100:.2f}%")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <image_path>")
    else:
        predict_image(sys.argv[1])

