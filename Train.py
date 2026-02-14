# Train.py (EfficientNetB0 with robust weights fallback + explicit RGB)
import os
import sys
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import glob
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
from tensorflow.keras.models import Sequential
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(PROJECT_DIR, "Real and Fake Faces Archive/real_vs_fake/real-vs-fake/train")
save_model = os.path.join(PROJECT_DIR, "deepfake_detection_model.h5")

if not os.path.isdir(dataset_path):
    raise SystemExit(f"Dataset folder not found: {dataset_path}")

# Hyperparams
IMG_SIZE = (224, 224)
BATCH_SIZE = 32   # increased for faster training
EPOCHS = 30       # increased for full dataset
EARLY_STOP_PATIENCE = 7  # wait longer before early stopping

# Build a dataframe of all training images
train_real_dir = os.path.join(dataset_path, "real")
train_fake_dir = os.path.join(dataset_path, "fake")

real_files = sorted(glob.glob(os.path.join(train_real_dir, "*")))
fake_files = sorted(glob.glob(os.path.join(train_fake_dir, "*")))

print(f"Found {len(real_files)} real and {len(fake_files)} fake images")
if len(real_files) == 0 or len(fake_files) == 0:
    raise SystemExit(f"No images found in dataset directories.")

# Use all available images
df = pd.DataFrame({
    "filepath": real_files + fake_files,
    "label": ["real"] * len(real_files) + ["fake"] * len(fake_files)
})

# stratified split into train/val
train_df, val_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)

# Training augmentation
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    horizontal_flip=True,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1
)

val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train = train_datagen.flow_from_dataframe(
    train_df,
    x_col="filepath",
    y_col="label",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=True,
    color_mode="rgb"
)

val = val_datagen.flow_from_dataframe(
    val_df,
    x_col="filepath",
    y_col="label",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False,
    color_mode="rgb"
)

tf.keras.backend.clear_session()

# Try to load imagenet weights; if that fails, fall back to weights=None
use_weights = "imagenet"
try:
    print("Attempting to create EfficientNetB0 with pretrained ImageNet weights...")
    backbone = EfficientNetB0(include_top=False, weights=use_weights, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    print("Loaded EfficientNetB0 with weights='imagenet'.")
except Exception as e:
    print("Warning: could not load imagenet weights (falling back to random init).")
    print("Reason:", repr(e))
    backbone = EfficientNetB0(include_top=False, weights=None, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))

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

model.compile(
    loss="binary_crossentropy",
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    metrics=["accuracy"]
)

model.summary()

# Callbacks with adjusted patience for larger dataset
checkpoint = ModelCheckpoint(save_model, monitor="val_accuracy", save_best_only=True, verbose=1)
earlystop = EarlyStopping(monitor="val_loss", patience=EARLY_STOP_PATIENCE, restore_best_weights=True, verbose=1)
reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=4, verbose=1)

hist = model.fit(
    train,
    epochs=EPOCHS,
    validation_data=val,
    callbacks=[checkpoint, earlystop, reduce_lr]
)

print("Training finished. Model (best) saved to:", save_model)
