import os
import cv2
import numpy as np

# CONFIG
video_dir = 'processed_sequences'  # Folder where your videos are stored
output_dir = 'processed_npy_sequences'  # Folder where .npy files will be saved
frame_size = (64, 64)
sequence_length = 30

os.makedirs(output_dir, exist_ok=True)

for label in os.listdir(video_dir):
    label_folder = os.path.join(video_dir, label)
    output_label_folder = os.path.join(output_dir, label)
    os.makedirs(output_label_folder, exist_ok=True)

    for video_file in os.listdir(label_folder):
        if not video_file.endswith('.mp4'):
            continue

        cap = cv2.VideoCapture(os.path.join(label_folder, video_file))
        frames = []
        success = True

        while success:
            success, frame = cap.read()
            if not success:
                break
            frame = cv2.resize(frame, frame_size)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)

        cap.release()

        # Split video into sequences of fixed length
        total_sequences = len(frames) // sequence_length
        for i in range(total_sequences):
            clip = frames[i * sequence_length: (i + 1) * sequence_length]
            clip = np.array(clip)
            save_path = os.path.join(output_label_folder, f"{os.path.splitext(video_file)[0]}_{i}.npy")
            np.save(save_path, clip)
print("✅ Done. All videos converted to .npy clips.")
