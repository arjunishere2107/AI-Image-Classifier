
import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
import sys

from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)

model = MobileNetV2(weights="imagenet")

def classify_and_visualize(image_path):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to load image.")

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (224, 224))

    batch = np.expand_dims(resized.astype(np.float32), axis=0)
    batch = preprocess_input(batch)

    predictions = model.predict(batch, verbose=0)
    results = decode_predictions(predictions, top=5)[0]

    labels = [label.replace("_", " ").title() for _, label, _ in results]
    scores = [float(score) * 100 for _, _, score in results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(rgb)
    axes[0].set_title("Input Image")
    axes[0].axis("off")

    axes[1].barh(labels[::-1], scores[::-1])
    axes[1].set_title("Top 5 Predictions")
    axes[1].set_xlabel("Confidence (%)")

    plt.tight_layout()
    plt.savefig("prediction_result.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python src/visualize.py <image_path>")
    else:
        classify_and_visualize(sys.argv[1])
