from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import TimeDistributed, Conv2D, MaxPooling2D, Flatten, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint
from data_generator import VideoSequenceGenerator

# Initialize generator
train_gen = VideoSequenceGenerator('processed_npy_sequences', batch_size=4, sequence_length=20)
class_map = train_gen.get_class_map()
print("Label Map:", class_map)

# Model
model = Sequential([
    TimeDistributed(Conv2D(32, (3, 3), activation='relu'), input_shape=(30, 64, 64, 3)),
    TimeDistributed(MaxPooling2D(2, 2)),
    TimeDistributed(Conv2D(64, (3, 3), activation='relu')),
    TimeDistributed(MaxPooling2D(2, 2)),
    TimeDistributed(Flatten()),
    Dropout(0.5),
    LSTM(128, return_sequences=True),
    Dropout(0.3),
    LSTM(64),
    Dense(len(class_map), activation='softmax')
])

model.compile(optimizer=Adam(learning_rate=1e-4),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train
model.fit(train_gen, epochs=10)

# Save
model.save("cnn_lstm_behavior_model.keras")
print("✅ Model saved as cnn_lstm_behavior_model.keras")
