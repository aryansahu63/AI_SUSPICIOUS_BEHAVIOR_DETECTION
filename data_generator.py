import os
import numpy as np
import tensorflow as tf

class VideoSequenceGenerator(tf.keras.utils.Sequence):
    def __init__(self, data_dir, batch_size=4, sequence_length=30):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.classes = sorted(os.listdir(data_dir))
        self.class_map = {label: idx for idx, label in enumerate(self.classes)}
        self.files = []

        for label in self.classes:
            class_dir = os.path.join(data_dir, label)
            for file in os.listdir(class_dir):
                if file.endswith(".npy"):
                    self.files.append((os.path.join(class_dir, file), self.class_map[label]))

        np.random.shuffle(self.files)

    def __len__(self):
        return int(np.ceil(len(self.files) / self.batch_size))

    def __getitem__(self, idx):
        batch = self.files[idx * self.batch_size:(idx + 1) * self.batch_size]
        X, y = [], []

        for path, label in batch:
            frames = np.load(path)
            frames = frames.astype(np.float32)  # 💡 Force float32 to save memory

            if frames.shape[0] >= self.sequence_length:
                frames = frames[:self.sequence_length]
            else:
                padding = [frames[0]] * (self.sequence_length - len(frames))
                frames = np.array(padding + list(frames), dtype=np.float32)

            X.append(frames / 255.0)
            y.append(label)

        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)

    def get_class_map(self):
        return self.class_map
