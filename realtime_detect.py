import cv2
import numpy as np
import pyttsx3
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("model/traffic_sign_model.h5")

# Class labels (MUST match training folder order)
labels = ["NoEntry", "Pedestrian", "SpeedLimit", "Stop", "Yield"]

# Voice engine
engine = pyttsx3.init()
engine.setProperty("rate", 160)

last_spoken = ""

# Open webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Fullscreen window
window_name = "Driver Assistance System"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

# Stabilization parameters
stable_label = ""
stable_count = 0
STABLE_FRAMES = 15
CONFIDENCE_THRESHOLD = 0.95

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocess frame
    img = cv2.resize(frame, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # Prediction
    preds = model.predict(img, verbose=0)
    class_id = np.argmax(preds)
    label = labels[class_id]
    confidence = np.max(preds)

    # Stabilization logic
    if confidence > CONFIDENCE_THRESHOLD:
        if label == stable_label:
            stable_count += 1
        else:
            stable_label = label
            stable_count = 1
    else:
        stable_label = ""
        stable_count = 0

    # Display & voice ONLY if stable
    if stable_count >= STABLE_FRAMES:
        display_text = f"{stable_label} ({confidence*100:.1f}%)"
        cv2.putText(frame, display_text, (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        if stable_label != last_spoken:
            engine.say(stable_label + " ahead")
            engine.runAndWait()
            last_spoken = stable_label

    cv2.imshow(window_name, frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
