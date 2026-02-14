# sanity_check.py
import tensorflow as tf
print("TensorFlow:", tf.__version__)
print("Physical GPUs:", tf.config.list_physical_devices('GPU'))
from tensorflow.keras.applications import EfficientNetB0
m = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224,224,3))
print("EfficientNetB0 created OK")
