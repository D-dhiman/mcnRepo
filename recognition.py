# recognition.py
# ---------------------------------
# Train a Sign Language Recognition Model directly from VIDEOS
# Using MobileNetV2 + Data Augmentation + Fine-tuning
# ---------------------------------

import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight

# ---------------------------------
# CONFIG
# ---------------------------------
DATASET_PATH = 'videos'    # Folder containing subfolders with videos
IMG_SIZE = (128, 128)
EPOCHS = 25
BATCH_SIZE = 32
FRAME_SKIP = 5   # use every 5th frame from each video to avoid redundancy

# ---------------------------------
# Split by Video (not frames)
# ---------------------------------
def get_video_split(dataset_path, test_size=0.2):
    all_videos, all_labels = [], []
    for label in sorted(os.listdir(dataset_path)):
        label_dir = os.path.join(dataset_path, label)
        if not os.path.isdir(label_dir):
            continue
        files = [os.path.join(label_dir, f) for f in os.listdir(label_dir) if f.endswith(('.mp4', '.avi'))]
        all_videos.extend(files)
        all_labels.extend([label] * len(files))

    train_videos, val_videos, y_train, y_val = train_test_split(
        all_videos, all_labels, test_size=test_size, random_state=42, stratify=all_labels
    )
    return train_videos, val_videos, sorted(os.listdir(dataset_path))

# ---------------------------------
# Extract Frames from Videos
# ---------------------------------
def load_videos(video_list, label_names):
    X, y = [], []
    for video_path in video_list:
        label_name = os.path.basename(os.path.dirname(video_path))
        label_idx = label_names.index(label_name)

        cap = cv2.VideoCapture(video_path)
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1

            # Skip frames to avoid redundancy
            if frame_count % FRAME_SKIP != 0:
                continue

            # Skip blurry frames
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if cv2.Laplacian(gray, cv2.CV_64F).var() < 20:
                continue

            frame = cv2.resize(frame, IMG_SIZE)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            X.append(frame)
            y.append(label_idx)

        cap.release()

    X = np.array(X, dtype="float32") / 255.0
    y = to_categorical(np.array(y))
    print(f"✅ Extracted {len(X)} frames from {len(video_list)} videos.")
    return X, y

# ---------------------------------
# Load Data
# ---------------------------------
train_videos, val_videos, LABELS = get_video_split(DATASET_PATH)
X_train, y_train = load_videos(train_videos, LABELS)
X_val, y_val = load_videos(val_videos, LABELS)

# ---------------------------------
# Data Augmentation
# ---------------------------------
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True
)
datagen.fit(X_train)

# ---------------------------------
# Model (MobileNetV2 Transfer Learning)
# ---------------------------------
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(*IMG_SIZE, 3))
base_model.trainable = False  # freeze for initial training

x = GlobalAveragePooling2D()(base_model.output)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
output = Dense(len(LABELS), activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# ---------------------------------
# Callbacks
# ---------------------------------
checkpoint = ModelCheckpoint('best_model.h5', monitor='val_accuracy', save_best_only=True, verbose=1)
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, verbose=1)

# ---------------------------------
# Class Balancing
# ---------------------------------
y_train_int = np.argmax(y_train, axis=1)
class_weights = compute_class_weight('balanced', classes=np.unique(y_train_int), y=y_train_int)
class_weights = dict(enumerate(class_weights))

# ---------------------------------
# Initial Training
# ---------------------------------
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    callbacks=[checkpoint, lr_scheduler],
    class_weight=class_weights
)

# ---------------------------------
# Fine-tuning
# ---------------------------------
print("\n🔧 Fine-tuning last 30 layers of MobileNetV2...")
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss='categorical_crossentropy', metrics=['accuracy'])

fine_tune_history = model.fit(
    datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
    validation_data=(X_val, y_val),
    epochs=10,
    callbacks=[checkpoint, lr_scheduler],
    class_weight=class_weights
)

# ---------------------------------
# Evaluate
# ---------------------------------
val_loss, val_acc = model.evaluate(X_val, y_val)
print(f"\n✅ Final Validation Accuracy: {val_acc:.2f}")
print("Best model saved as best_model.h5")

# Save label names for detection
with open('labels.txt', 'w') as f:
    for label in LABELS:
        f.write(label + '\n')
