import cv2
import numpy as np
import tensorflow as tf
import time
import os

# Load trained model
MODEL_PATH = 'best_model.h5'
model = tf.keras.models.load_model(MODEL_PATH)

# Labels
LABELS = sorted(os.listdir('videos'))

# Webcam
cap = cv2.VideoCapture(0)

prev_time = 0
predictions = []

print("Press 'q' to quit the window")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # --- Preprocessing for stability ---
    frame_blur = cv2.GaussianBlur(frame, (3, 3), 0)
    img = cv2.resize(frame_blur, (128, 128))
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)

    # --- Prediction ---
    preds = model.predict(img, verbose=0)
    predictions.append(preds[0])

    # Use longer averaging window
    if len(predictions) > 30:
        predictions.pop(0)

    avg_preds = np.mean(predictions, axis=0)
    conf = np.max(avg_preds)
    pred_label = LABELS[np.argmax(avg_preds)] if conf > 0.6 else "No gesture"

    # FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time) if prev_time else 0
    prev_time = current_time

    # Display
    cv2.putText(frame, f'Prediction: {pred_label}', (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
    cv2.putText(frame, f'Conf: {conf:.2f}', (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(frame, f'FPS: {int(fps)}', (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    cv2.imshow('Sign Language Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
