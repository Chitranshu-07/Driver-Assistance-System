import cv2
import numpy as np
import time
import os
import json
from gtts import gTTS
from playsound import playsound
from tensorflow.keras.models import load_model

# ================= MODEL =================
model = load_model("model/traffic_sign_model.h5")
labels = ["NoEntry", "Pedestrian", "SpeedLimit", "Yield", "stop"]

# ================= CAMERA =================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

cv2.namedWindow("Traffic Sign Detection", cv2.WINDOW_NORMAL)

# ================= PARAMETERS =================
CONFIDENCE_THRESHOLD = 0.5
MIN_AREA = 600
VOICE_INTERVAL = 3.0

last_voice_time = 0
current_label = None

print("🚀 Google TTS system started")

# ================= SHARED FILE UPDATE =================
def update_detection(sign, confidence):
    data = {
        "sign": sign,
        "confidence": float(confidence)
    }
    with open("detection.json", "w") as f:
        json.dump(data, f)

# ================= VOICE FUNCTION =================
def speak(text):
    tts = gTTS(text=text, lang="en")
    tts.save("voice.mp3")
    playsound("voice.mp3")
    os.remove("voice.mp3")

# ================= MAIN LOOP =================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    sign_visible = False  # 🔑 RESET EVERY FRAME

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    lower_red1 = np.array([0, 90, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 90, 50])
    upper_red2 = np.array([180, 255, 255])

    mask = cv2.inRange(hsv, lower_red1, upper_red1) + \
           cv2.inRange(hsv, lower_red2, upper_red2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)

        if area > MIN_AREA:
            x, y, w, h = cv2.boundingRect(cnt)
            roi = frame[y:y+h, x:x+w]

            if roi.size != 0:
                roi = cv2.resize(roi, (224, 224))
                roi = roi / 255.0
                roi = np.expand_dims(roi, axis=0)

                preds = model.predict(roi, verbose=0)
                class_id = np.argmax(preds)
                confidence = np.max(preds)
                label = labels[class_id]

                if label.lower() in ["stop", "noentry"] and confidence > CONFIDENCE_THRESHOLD:
                    sign_visible = True
                    current_label = label

                    # 🔴 UPDATE SHARED FILE
                    update_detection(label.upper(), confidence)

                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 3)
                    cv2.putText(frame, label.upper(), (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

                    print(f"✅ Detected: {label} | Confidence: {confidence:.2f}")

    # ================= VOICE LOGIC =================
    current_time = time.time()

    if sign_visible and current_label is not None:
        if current_time - last_voice_time >= VOICE_INTERVAL:
            print(f"🔊 Speaking: {current_label} ahead")
            speak(current_label + " ahead")
            last_voice_time = current_time
    else:
        # 🟢 RESET WHEN NOTHING IS DETECTED
        current_label = None
        last_voice_time = 0
        update_detection("SAFE", 0.0)

    cv2.imshow("Traffic Sign Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
