# Rule-Based Dual-Person Pose & Gesture Tracking

A real-time, zero-ML, fully rule-based gesture detection system built with MediaPipe Tasks API, OpenCV, and Streamlit. This application supports **simultaneous 2-person tracking** with independent gesture state logic.

## Features
- **Dual-Person Tracking**: Uses `mediapipe.tasks.vision.PoseLandmarker` to track up to 2 people at once.
- **Zero Machine Learning Models**: Completely rule-based. Detects gestures by comparing the physical Y-coordinates of landmarks.
- **Left/Right Inversion Fixed**: System properly mirrors the user's physical sides to the screen (e.g., your real right hand matches "Right Hand").
- **Temporal Stability**: Independent smoothing buffers for each tracked person.
- **Color Coded**: Person 1 is rendered in Cyan, Person 2 in Magenta.
- **Robust macOS Webcam**: Implements `cv2.CAP_AVFOUNDATION` fallback loops for M1/M2 Apple Silicon stability.

## Supported Gestures
- Head (Left/Right/Up/Down)
- Left Hand Raised
- Right Hand Raised
- Both Hands Raised
- Left Leg Raised
- Right Leg Raised
- Sitting
- Standing

## Setup Instructions

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```
2. **Download Task Model**
   MediaPipe requires a small (5MB) core graph. Run:
   ```bash
   curl -o pose_landmarker.task -L https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task
   ```
3. **Run the Application**
   ```bash
   streamlit run app.py
   ```
