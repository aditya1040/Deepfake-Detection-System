
import streamlit as st
import sys
import os

st.write("Python Executable:", sys.executable)
st.write("Environment PATH:", os.environ.get('PATH'))
st.write("Sys Path:", sys.path)

try:
    import tensorflow as tf
    st.write("TensorFlow Version:", tf.__version__)
    st.write("TensorFlow File:", tf.__file__)
except ImportError as e:
    st.error(f"Failed to import TensorFlow: {e}")

try:
    from tensorflow.keras.models import load_model
    st.write("Keras load_model imported successfully")
except ImportError as e:
    st.error(f"Failed to import load_model: {e}")
