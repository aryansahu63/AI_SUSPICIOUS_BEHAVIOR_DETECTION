import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from collections import deque
import os

# Load trained model
model = tf.keras.models.load_model("cnn_lstm_behavior_model.h5")

# Define class mapping
class_names = ['Fight', 'Normal']
SEQ_LEN = 30
FRAME_SIZE = (64, 64)

# Load YOLOv8
yolo_model = YOLO("yolov8n.pt")  # or yolov8s.pt

# Initialize Deep SORT
tracker = DeepSort(max_age=30)

# Video capture
cap = cv2.VideoCapture(0)  # Change to file path if using video file

# Store frame history per track ID
track_history = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = yolo_model(frame)[0]
    detections = []

    for box in results.boxes:
        cls = int(box.cls[0])
        if cls == 0:  # Person class only
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections.append(([x1, y1, x2 - x1, y2 - y1], box.conf[0], 'person'))

    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        l, t, w, h = track.to_ltrb()
        x1, y1, x2, y2 = map(int, [l, t, w, h])

        # Initialize deque for new track
        if track_id not in track_history:
            track_history[track_id] = deque(maxlen=SEQ_LEN)

        # Add frame to history
        person_crop = frame[y1:y2, x1:x2]
        try:
            resized = cv2.resize(person_crop, FRAME_SIZE)
            track_history[track_id].append(resized / 255.0)
        except:
            continue

        # Predict behavior if sequence ready
        if len(track_history[track_id]) == SEQ_LEN:
            seq = np.array(track_history[track_id], dtype=np.float32)
            seq = np.expand_dims(seq, axis=0)
            prediction = model.predict(seq, verbose=0)
            label = class_names[np.argmax(prediction)]
            color = (0, 0, 255) if label == "Fight" else (0, 255, 0)
            cv2.putText(frame, f"{label}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    cv2.imshow("Real-Time Behavior Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
