# Predict.py (EfficientNet preprocessing, explicit RGB)
import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_DIR, "deepfake_detection_model.h5")
IMG_SIZE = (224, 224)

if not os.path.exists(MODEL_PATH):
    raise SystemExit(f"Model not found: {MODEL_PATH}\nRun Train.py to create it (or place an existing .h5 here).")

model = load_model(MODEL_PATH)

def preprocess_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)  # explicit color read
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    return img

if __name__ == "__main__":
    import sys

    # If image path provided as argument, use that
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        if not os.path.exists(image_path):
            print(f"Error: Image not found: {image_path}")
            sys.exit(1)

        x = preprocess_image(image_path)
        prob = float(model.predict(x)[0][0])
        label = "real" if prob > 0.5 else "fake"
        print(f"\nPrediction for: {image_path}")
        print(f"Prediction probability (>0.5 means real): {prob:.3f}")
        print(f"Predicted label: {label}")
        sys.exit(0)

    # Otherwise try to pick an example image from the test dataset
    import glob
    test_path = os.path.join(PROJECT_DIR, "Real and Fake Faces Archive/real_vs_fake/real-vs-fake/test")
    real_folder = os.path.join(test_path, "real")
    fake_folder = os.path.join(test_path, "fake")
    files = glob.glob(os.path.join(real_folder, "*")) + glob.glob(os.path.join(fake_folder, "*"))
    if not files:
        print("No test images found. Looking in:", test_path)
        print("Expected structure: test/real/* and test/fake/*")
        print("\nUsage:")
        print("  1. Run without arguments to test a random image from the test set")
        print("  2. Provide an image path to test that specific image:")
        print(f"     python {sys.argv[0]} /path/to/image.jpg")
    else:
        path = files[0]
        x = preprocess_image(path)
        pred = model.predict(x)
        prob = float(pred[0][0])
        label = "fake" if prob < 0.5 else "real"
        print("File:", path)
        print(f"Prediction probability (>0.5 means real): {prob:.3f}")
        print("Predicted label:", label)
