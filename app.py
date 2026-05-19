import streamlit as st
import cv2
import mediapipe as mp
import time
import os
from collections import deque, Counter
from utils import initialize_webcam, detect_gesture, get_head_orientation, is_left_hand_raised, is_right_hand_raised, is_left_leg_raised, is_right_leg_raised, mp_pose, mp_drawing

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.framework.formats import landmark_pb2

# --- Page Config ---
st.set_page_config(
    page_title="Dual-Person Gesture Tracking",
    page_icon="👯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Aesthetics ---
st.markdown("""
<style>
    .reportview-container { background: #0E1117; }
    .metric-card {
        background-color: #262730; border-radius: 10px; padding: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3); text-align: center; margin-bottom: 15px;
    }
    .metric-title { color: #FAFAFA; font-size: 1.1rem; font-weight: 600; margin-bottom: 5px; }
    .metric-value { font-size: 1.8rem; font-weight: 700; }
    .main-header {
        font-size: 2.5rem; font-weight: 800;
        background: -webkit-linear-gradient(#00C9FF, #92FE9D);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0px;
    }
    .status-panel { background-color: #1E1E1E; padding: 10px; border-radius: 6px; font-family: monospace; font-size: 1rem; margin-bottom: 5px;}
    .p1-color { color: #00FFFF; } /* Cyan */
    .p2-color { color: #FF00FF; } /* Magenta */
</style>
""", unsafe_allow_html=True)

# --- App State ---
if 'run' not in st.session_state:
    st.session_state['run'] = False

# --- UI Layout ---
st.markdown('<h1 class="main-header">👯 Dual-Person Pose & Gesture Tracking</h1>', unsafe_allow_html=True)
st.markdown("Fully rule-based tracking for up to 2 people using MediaPipe Tasks API.")

# Sidebar
with st.sidebar:
    st.header("⚙️ Controls")
    start_btn = st.button("▶️ Start Webcam", use_container_width=True)
    stop_btn = st.button("⏹️ Stop Webcam", use_container_width=True)
    
    if start_btn: st.session_state['run'] = True
    if stop_btn: st.session_state['run'] = False
        
    st.markdown("---")
    st.header("🔍 Person 1 (Left)")
    p1_head_ph = st.empty()
    p1_gest_ph = st.empty()
    p1_head_ph.markdown("<div class='status-panel p1-color'>Head: OFF</div>", unsafe_allow_html=True)
    p1_gest_ph.markdown("<div class='status-panel p1-color'>Gesture: OFF</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.header("🔍 Person 2 (Right)")
    p2_head_ph = st.empty()
    p2_gest_ph = st.empty()
    p2_head_ph.markdown("<div class='status-panel p2-color'>Head: OFF</div>", unsafe_allow_html=True)
    p2_gest_ph.markdown("<div class='status-panel p2-color'>Gesture: OFF</div>", unsafe_allow_html=True)

# Main Layout
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📹 Live Camera Feed")
    frame_placeholder = st.empty()

with col2:
    st.subheader("🧠 Live Status")
    mode_placeholder = st.empty()
    fps_placeholder = st.empty()
    
    mode_placeholder.markdown(
        '<div class="metric-card"><div class="metric-title">Tracking Mode</div><div class="metric-value" style="color: #FF4B2B;">No Person Detected</div></div>', 
        unsafe_allow_html=True
    )
    fps_placeholder.markdown(
        '<div class="metric-card"><div class="metric-title">FPS</div><div style="color:#FFA500; font-size: 2.0rem; font-weight: 700;">0.0</div></div>', 
        unsafe_allow_html=True
    )

# --- Smoothing Buffers ---
HISTORY_LENGTH = 10
p1_gest_history = deque(maxlen=HISTORY_LENGTH)
p1_head_history = deque(maxlen=HISTORY_LENGTH)
p2_gest_history = deque(maxlen=HISTORY_LENGTH)
p2_head_history = deque(maxlen=HISTORY_LENGTH)

def draw_marker(image, landmarks, landmark_enum, color=(0, 255, 0), radius=10):
    h, w, _ = image.shape
    lm = landmarks[landmark_enum.value]
    if lm.visibility > 0.5:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(image, (cx, cy), radius, color, cv2.FILLED)
        cv2.circle(image, (cx, cy), radius + 5, (255, 255, 255), 2)

# --- Video Processing Loop ---
if st.session_state['run']:
    cap = initialize_webcam()
    if cap is None:
        st.error("Failed to initialize webcam. No cameras found.")
        st.session_state['run'] = False
        st.rerun()
    
    # Initialize MediaPipe Tasks API
    model_path = 'pose_landmarker.task'
    if not os.path.exists(model_path):
        st.error(f"Missing {model_path}! Please download it using: `curl -o pose_landmarker.task -L https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task`")
        st.stop()
        
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        output_segmentation_masks=False,
        num_poses=2,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    detector = vision.PoseLandmarker.create_from_options(options)
    
    prev_time = time.time()
    
    while st.session_state['run']:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
            
        frame = cv2.flip(frame, 1)
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        
        # Detection
        results = detector.detect(mp_image)
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        
        poses = results.pose_landmarks
        
        # Sort people left-to-right based on Nose X-coordinate
        # Nose is index 0. Smaller X means they are on the left side of the screen.
        if poses:
            poses = sorted(poses, key=lambda p: p[0].x)
            
        # Modes
        num_people = len(poses) if poses else 0
        if num_people == 0:
            mode_text = "No Person Detected"
            mode_color = "#FF4B2B"
        elif num_people == 1:
            mode_text = "Single Person Mode"
            mode_color = "#4CAF50"
        else:
            mode_text = "Dual Person Mode"
            mode_color = "#00C9FF"
            
        mode_placeholder.markdown(
            f'<div class="metric-card"><div class="metric-title">Tracking Mode</div><div class="metric-value" style="color: {mode_color};">{mode_text}</div></div>', 
            unsafe_allow_html=True
        )

        p1_raw_gest, p1_raw_head = "No Clear Gesture", "Head Unknown"
        p2_raw_gest, p2_raw_head = "No Clear Gesture", "Head Unknown"
        
        if num_people > 0:
            # Person 1 (Cyan)
            landmarks_1 = poses[0]
            
            # Convert to protobuf for drawing
            proto_1 = landmark_pb2.NormalizedLandmarkList()
            proto_1.landmark.extend([landmark_pb2.NormalizedLandmark(x=lm.x, y=lm.y, z=lm.z, visibility=lm.visibility) for lm in landmarks_1])
            mp_drawing.draw_landmarks(image_bgr, proto_1, mp_pose.POSE_CONNECTIONS,
                                      mp_drawing.DrawingSpec(color=(255, 255, 0), thickness=2, circle_radius=2), # Cyan (BGR)
                                      mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=1, circle_radius=1))
            
            p1_raw_gest, _ = detect_gesture(landmarks_1)
            p1_raw_head = get_head_orientation(landmarks_1)
            
            # Markers for Person 1
            if is_left_hand_raised(landmarks_1): draw_marker(image_bgr, landmarks_1, mp_pose.PoseLandmark.RIGHT_WRIST, color=(255, 255, 0))
            if is_right_hand_raised(landmarks_1): draw_marker(image_bgr, landmarks_1, mp_pose.PoseLandmark.LEFT_WRIST, color=(255, 255, 0))
            if is_left_leg_raised(landmarks_1): draw_marker(image_bgr, landmarks_1, mp_pose.PoseLandmark.RIGHT_KNEE, color=(0, 165, 255))
            if is_right_leg_raised(landmarks_1): draw_marker(image_bgr, landmarks_1, mp_pose.PoseLandmark.LEFT_KNEE, color=(0, 165, 255))

        if num_people > 1:
            # Person 2 (Magenta)
            landmarks_2 = poses[1]
            
            proto_2 = landmark_pb2.NormalizedLandmarkList()
            proto_2.landmark.extend([landmark_pb2.NormalizedLandmark(x=lm.x, y=lm.y, z=lm.z, visibility=lm.visibility) for lm in landmarks_2])
            mp_drawing.draw_landmarks(image_bgr, proto_2, mp_pose.POSE_CONNECTIONS,
                                      mp_drawing.DrawingSpec(color=(255, 0, 255), thickness=2, circle_radius=2), # Magenta (BGR)
                                      mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=1, circle_radius=1))
                                      
            p2_raw_gest, _ = detect_gesture(landmarks_2)
            p2_raw_head = get_head_orientation(landmarks_2)
            
            # Markers for Person 2
            if is_left_hand_raised(landmarks_2): draw_marker(image_bgr, landmarks_2, mp_pose.PoseLandmark.RIGHT_WRIST, color=(255, 0, 255))
            if is_right_hand_raised(landmarks_2): draw_marker(image_bgr, landmarks_2, mp_pose.PoseLandmark.LEFT_WRIST, color=(255, 0, 255))
            if is_left_leg_raised(landmarks_2): draw_marker(image_bgr, landmarks_2, mp_pose.PoseLandmark.RIGHT_KNEE, color=(0, 165, 255))
            if is_right_leg_raised(landmarks_2): draw_marker(image_bgr, landmarks_2, mp_pose.PoseLandmark.LEFT_KNEE, color=(0, 165, 255))

        # Handle Smoothing for Person 1
        if num_people > 0:
            p1_gest_history.append(p1_raw_gest)
            p1_head_history.append(p1_raw_head)
            p1_smooth_gest = Counter(p1_gest_history).most_common(1)[0][0]
            p1_smooth_head = Counter(p1_head_history).most_common(1)[0][0]
            
            p1_gest_ph.markdown(f"<div class='status-panel p1-color'>Gesture: {p1_smooth_gest}</div>", unsafe_allow_html=True)
            p1_head_ph.markdown(f"<div class='status-panel p1-color'>Head: {p1_smooth_head}</div>", unsafe_allow_html=True)
            
            # Draw Labels above Head 1
            h, w, _ = image_bgr.shape
            nose_1 = poses[0][0]
            nx1, ny1 = int(nose_1.x * w), int(nose_1.y * h)
            cv2.putText(image_bgr, f"P1: {p1_smooth_gest}", (max(nx1 - 80, 10), max(ny1 - 60, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(image_bgr, f"{p1_smooth_head}", (max(nx1 - 80, 10), max(ny1 - 30, 40)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        else:
            p1_gest_history.clear()
            p1_head_history.clear()
            p1_gest_ph.markdown("<div class='status-panel p1-color'>Gesture: OFF</div>", unsafe_allow_html=True)
            p1_head_ph.markdown("<div class='status-panel p1-color'>Head: OFF</div>", unsafe_allow_html=True)

        # Handle Smoothing for Person 2
        if num_people > 1:
            p2_gest_history.append(p2_raw_gest)
            p2_head_history.append(p2_raw_head)
            p2_smooth_gest = Counter(p2_gest_history).most_common(1)[0][0]
            p2_smooth_head = Counter(p2_head_history).most_common(1)[0][0]
            
            p2_gest_ph.markdown(f"<div class='status-panel p2-color'>Gesture: {p2_smooth_gest}</div>", unsafe_allow_html=True)
            p2_head_ph.markdown(f"<div class='status-panel p2-color'>Head: {p2_smooth_head}</div>", unsafe_allow_html=True)
            
            # Draw Labels above Head 2
            nose_2 = poses[1][0]
            nx2, ny2 = int(nose_2.x * w), int(nose_2.y * h)
            cv2.putText(image_bgr, f"P2: {p2_smooth_gest}", (max(nx2 - 80, 10), max(ny2 - 60, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
            cv2.putText(image_bgr, f"{p2_smooth_head}", (max(nx2 - 80, 10), max(ny2 - 30, 40)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        else:
            p2_gest_history.clear()
            p2_head_history.clear()
            p2_gest_ph.markdown("<div class='status-panel p2-color'>Gesture: OFF</div>", unsafe_allow_html=True)
            p2_head_ph.markdown("<div class='status-panel p2-color'>Head: OFF</div>", unsafe_allow_html=True)
            
        # Calculate FPS
        curr_time = time.time()
        fps = 1 / (max(curr_time - prev_time, 0.001))
        prev_time = curr_time
            
        # Update Video Frame
        image_disp = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(image_disp, channels="RGB", use_container_width=True)
        
        # Update FPS
        fps_placeholder.markdown(
            f'<div class="metric-card"><div class="metric-title">FPS</div><div style="color:#FFA500; font-size: 2.0rem; font-weight: 700;">{fps:.1f}</div></div>', 
            unsafe_allow_html=True
        )
            
    cap.release()
elif not st.session_state['run']:
    frame_placeholder.info("Webcam stopped. Click 'Start Webcam' in the sidebar to begin.")
