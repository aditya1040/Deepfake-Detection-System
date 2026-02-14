# App.py (Streamlit app - explicit RGB + EfficientNet preprocess)
import os
# os.environ["TF_USE_LEGACY_KERAS"] = "1"  # use Keras 2 for old .h5 model compat
import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_DIR, "deepfake_detection_model.h5")
IMG_SIZE = (224, 224)

st.title("Deepfake Detector (EfficientNet)")

if not os.path.exists(MODEL_PATH):
    st.warning(f"Model not found at {MODEL_PATH}. Run Train.py first to create it.")
else:
    # Recreate model architecture
    from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.applications import EfficientNetB0

    try:
        # Try full model load first
        model = load_model(MODEL_PATH, compile=False)
    except (TypeError, ValueError):
        # Fallback: recreate architecture and load weights
        print("Falling back to architecture recreation...")
        backbone = EfficientNetB0(include_top=False, weights=None, input_shape=(224, 224, 3))
        backbone.trainable = False
        
        model = Sequential([
            backbone,
            GlobalAveragePooling2D(),
            Dense(256, activation="relu"),
            BatchNormalization(),
            Dropout(0.3),
            Dense(64, activation="relu"),
            Dropout(0.1),
            Dense(1, activation="sigmoid")
        ])
        model.load_weights(MODEL_PATH)


    uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)  # BGR
        if img is None:
            st.error("Could not read image. Try another file.")
        else:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            st.image(img_rgb, caption="Input image", use_container_width=True)

            x = cv2.resize(img, IMG_SIZE)
            x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
            x = np.expand_dims(x, axis=0)
            x = preprocess_input(x)
            prob = float(model.predict(x)[0][0])
            label = "Real" if prob > 0.5 else "Fake"
            st.write(f"Prediction: **{label}** (probability of being real: {prob:.3f})")
