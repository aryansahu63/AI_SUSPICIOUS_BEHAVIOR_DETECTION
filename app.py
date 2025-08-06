import streamlit as st
import cv2
import numpy as np
import tensorflow as tf

# App Config
st.set_page_config(page_title="Behavior Detection", layout="centered")

# Load the model
model = tf.keras.models.load_model("cnn_lstm_behavior_model.keras")

# Constants
SEQUENCE_LENGTH = 30
FRAME_WIDTH = 64
FRAME_HEIGHT = 64
class_names = ["Fight", "Normal"]

def preprocess_frame(frame):
    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
    return frame / 255.0

# Initialize session state to control webcam
if 'video_running' not in st.session_state:
    st.session_state.video_running = False

def main():
    st.markdown("<h1 style='text-align: center; color: #00aaff;'>🧠 Suspicious Behavior Detection</h1>", unsafe_allow_html=True)
    st.markdown("<h4 style='text-align: center;'>Real-Time Webcam Monitoring using Deep Learning</h4>", unsafe_allow_html=True)
    st.markdown("---")

    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("▶️ Start Live Video"):
            st.session_state.video_running = True

    with col2:
        if st.button("⛔ Stop Live Video"):
            st.session_state.video_running = False

    stframe = st.empty()

    if st.session_state.video_running:
        cap = cv2.VideoCapture(0)
        frames = []

        while cap.isOpened() and st.session_state.video_running:
            ret, frame = cap.read()
            if not ret:
                st.warning("❌ Failed to access the webcam.")
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            processed = preprocess_frame(rgb_frame)
            frames.append(processed)

            if len(frames) == SEQUENCE_LENGTH:
                input_sequence = np.expand_dims(np.array(frames), axis=0)
                prediction = model.predict(input_sequence)[0]
                label = class_names[np.argmax(prediction)]

                cv2.putText(rgb_frame, f"Prediction: {label}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)
                frames.pop(0)

            stframe.image(rgb_frame, channels="RGB")

        cap.release()
        st.success("🛑 Webcam stopped.")

    st.markdown("---")
    st.markdown("""
        <div style='text-align: center; color: grey; font-size: 14px;'>
            🔧 Project by <b>Aryan</b>, 
            Built with ❤️ using Streamlit & TensorFlow
        </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
