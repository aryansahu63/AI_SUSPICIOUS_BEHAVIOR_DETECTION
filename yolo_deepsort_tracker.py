import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import tensorflow as tf
from collections import deque

# Load models
yolo_model = YOLO("yolov8n.pt")
behavior_model = tf.keras.models.load_model("cnn_lstm_behavior_model.h5")

# Label map
label_map = {0: "Fight", 1: "Normal"}

# Tracker and buffer
tracker = DeepSort(max_age=30)
frame_buffer = {}

# Webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = yolo_model(frame)[0]
    detections = []

    if results.boxes is not None:
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            if cls == 0:  # only person
                detections.append(([x1, y1, x2, y2], conf, cls))

    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        l, t, r, b = map(int, track.to_ltrb())
        obj_frame = frame[t:b, l:r]

        if obj_frame.size == 0:
            continue

        resized = cv2.resize(obj_frame, (64, 64))
        norm_frame = resized / 255.0

        if track_id not in frame_buffer:
            frame_buffer[track_id] = deque(maxlen=30)
        frame_buffer[track_id].append(norm_frame)

        buffer = frame_buffer[track_id]
        if len(buffer) >= 16:  # allow earlier detection
            padded = list(buffer)
            if len(padded) < 30:
                padded = [padded[0]] * (30 - len(padded)) + padded
            input_seq = np.expand_dims(np.array(padded[-30:]), axis=0)
            prediction = behavior_model.predict(input_seq, verbose=0)
            label = label_map[np.argmax(prediction)]

            color = (0, 255, 0) if label == "Normal" else (0, 0, 255)
            cv2.putText(frame, f"{label} - ID {track_id}", (l, t - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.rectangle(frame, (l, t), (r, b), color, 2)

    cv2.imshow("Behavior Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
