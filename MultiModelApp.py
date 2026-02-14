# MultiModelApp.py
import os
import tensorflow as tf
import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# --- Configuration ---
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
# Models are in ../models/ relative to Older/
MODELS_DIR = os.path.join(os.path.dirname(PROJECT_DIR), "models")
IMG_SIZE = (224, 224)

# --- Preprocessing Functions ---
def preprocess_efficientnet(x):
    return tf.keras.applications.efficientnet.preprocess_input(x)

def preprocess_mobilenet_v2(x):
    return tf.keras.applications.mobilenet_v2.preprocess_input(x)

def preprocess_mobilenet_v3(x):
    return tf.keras.applications.mobilenet_v3.preprocess_input(x)

def preprocess_densenet(x):
    return tf.keras.applications.densenet.preprocess_input(x)

def preprocess_ghostnet(x):
    # GhostNet expects [-1, 1]
    return (tf.cast(x, tf.float32) - 127.5) / 127.5

# --- Model Configuration Map ---
# Matches train_bench.py logic
MODEL_CONFIGS = {
    "EfficientNetB0_best.h5": {
        "preprocess": preprocess_efficientnet,
        "name": "EfficientNet B0"
    },
    "MobileNetV2_best.h5": {
        "preprocess": preprocess_mobilenet_v2,
        "name": "MobileNet V2"
    },
    "MobileNetV3Small_best.h5": {
        "preprocess": preprocess_mobilenet_v3,
        "name": "MobileNet V3 Small"
    },
    "DenseNet121_best.h5": {
        "preprocess": preprocess_densenet,
        "name": "DenseNet 121"
    },
    "GhostNet_best.h5": {
        "preprocess": preprocess_ghostnet,
        "name": "GhostNet"
    }
}

# --- GhostNet Custom Object Support ---
has_ghostnet_lib = False
try:
    from keras_cv_attention_models import ghostnet
    has_ghostnet_lib = True
except ImportError:
    pass

def load_prediction_model(model_path):
    """
    Loads the model with compile=False to avoid compilation overhead/issues.
    """
    return load_model(model_path, compile=False)

def main():
    st.set_page_config(page_title="Deepfake Detector", layout="wide")
    
    st.title("🛡️ Deepfake Detection Hub")
    st.markdown("### Select a model and upload an image to check if it's Real or Fake.")

    # 1. List available models
    if not os.path.exists(MODELS_DIR):
        st.error(f"Models directory not found at: {MODELS_DIR}")
        return

    model_files = sorted([f for f in os.listdir(MODELS_DIR) if f.endswith(".h5")])
    if not model_files:
        st.error(f"No .h5 models found in {MODELS_DIR}")
        return

    # 2. Sidebar Controls
    st.sidebar.header("Configuration")
    selected_model_file = st.sidebar.selectbox(
        "Choose Model", 
        model_files,
        format_func=lambda x: MODEL_CONFIGS.get(x, {}).get("name", x)
    )
    
    # Check GhostNet requirements
    if "GhostNet" in selected_model_file and not has_ghostnet_lib:
        st.sidebar.warning("⚠️ `keras_cv_attention_models` not found. GhostNet might fail to load if it requires custom layers.")

    # 3. Load Model
    model_path = os.path.join(MODELS_DIR, selected_model_file)
    
    # Identify preprocessing function
    preprocess_func = None
    if selected_model_file in MODEL_CONFIGS:
        preprocess_func = MODEL_CONFIGS[selected_model_file]["preprocess"]
    else:
        # Fallback heuristic
        if "EfficientNet" in selected_model_file:
            preprocess_func = preprocess_efficientnet
        elif "MobileNetV2" in selected_model_file:
            preprocess_func = preprocess_mobilenet_v2
        elif "MobileNetV3" in selected_model_file:
            preprocess_func = preprocess_mobilenet_v3
        elif "DenseNet" in selected_model_file:
            preprocess_func = preprocess_densenet
        elif "GhostNet" in selected_model_file:
            preprocess_func = preprocess_ghostnet
        else:
            st.warning("Unknown model architecture. Defaulting to EfficientNet preprocessing.")
            preprocess_func = preprocess_efficientnet

    # Load model on selection change
    try:
        model = load_prediction_model(model_path)
        st.sidebar.success(f"Loaded: {selected_model_file}")
    except Exception as e:
        st.sidebar.error(f"Failed to load model: {e}")
        st.error(f"Error loading {selected_model_file}. See sidebar for details.")
        return

    # 4. File Uploader
    uploaded_file = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)
        
        with col2:
            st.subheader("Prediction Results")
            with st.spinner("Analyzing..."):
                # Read and Preprocess
                try:
                    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
                    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                    
                    if img is None:
                        st.error("Error decoding image.")
                    else:
                        # Convert BGR to RGB (OpenCV loads BGR, Models expect RGB)
                        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        
                        # Resize to model input size
                        img_resized = cv2.resize(img_rgb, IMG_SIZE)
                        
                        # Add batch dimension
                        img_batch = np.expand_dims(img_resized, axis=0)
                        
                        # Preprocess
                        img_preprocessed = preprocess_func(img_batch)
                        
                        # Predict
                        prediction = model.predict(img_preprocessed)
                        probability = float(prediction[0][0])
                        
                        # Display Raw Probability
                        st.metric("Raw Probability (Fake <-> Real)", f"{probability:.4f}")
                        
                        # Interpret
                        # Assuming 0 = Fake, 1 = Real based on directory structure in train_bench.py
                        # train_real_dir = .../real, train_fake_dir = .../fake
                        # binary_crossentropy usually maps first class (alphabetical?) to 0?
                        # In train_bench.py:
                        # df = pd.DataFrame({"label": ["real"]*... + ["fake"]*...})
                        # train = flow_from_dataframe(..., class_mode="binary")
                        # If classes are ["fake", "real"] (alphabetical), then fake=0, real=1.
                        # Using "real" > 0.5 checks out.
                        
                        if probability > 0.5:
                            label = "REAL"
                            confidence = probability
                            color = "green"
                        else:
                            label = "FAKE" 
                            confidence = 1.0 - probability
                            color = "red"
                        
                        st.markdown(f"## Prediction: <span style='color:{color}'>{label}</span>", unsafe_allow_html=True)
                        st.write(f"Confidence: **{confidence*100:.2f}%**")
                        st.progress(probability) # Visual bar from 0 (Fake) to 1 (Real)
                except Exception as e:
                    st.error(f"Error during prediction: {e}")

if __name__ == "__main__":
    main()
