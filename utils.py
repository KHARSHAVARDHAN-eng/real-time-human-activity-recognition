import cv2
import time
import mediapipe as mp

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def initialize_webcam():
    """
    Initializes webcam with deep fallback logic specifically for macOS Apple Silicon (M1/M2).
    """
    attempts = [
        (0, cv2.CAP_AVFOUNDATION, "CAP_AVFOUNDATION"),
        (1, cv2.CAP_AVFOUNDATION, "CAP_AVFOUNDATION"),
        (0, cv2.CAP_ANY, "CAP_ANY"),
        (1, cv2.CAP_ANY, "CAP_ANY"),
        (2, cv2.CAP_AVFOUNDATION, "CAP_AVFOUNDATION"),
        (2, cv2.CAP_ANY, "CAP_ANY")
    ]
    
    for index, backend, backend_name in attempts:
        print(f"Attempting camera initialization: index={index}, backend={backend_name}")
        cap = cv2.VideoCapture(index, backend)
        
        if cap.isOpened():
            print(f"Camera opened at index={index} with backend={backend_name}. Waiting 2 seconds for macOS warmup...")
            time.sleep(2)
            
            # Verify frame capture
            ret, frame = cap.read()
            if ret:
                print(f"SUCCESS: Successfully initialized webcam and captured frame at index {index} using {backend_name}.")
                return cap
            else:
                print(f"FAILURE: Camera opened but failed to capture frames (ret=False) at index={index}, backend={backend_name}.")
                cap.release()
                cv2.destroyAllWindows()
        else:
            print(f"FAILURE: cap.isOpened() returned False for index={index}, backend={backend_name}.")
            cap.release()
            cv2.destroyAllWindows()
            
    print("FATAL: Failed to initialize webcam after trying all combinations.")
    return None

# --- Modular Gesture Logic ---
# MediaPipe Y-axis goes from 0 (top) to 1 (bottom).
# So "higher" means a smaller Y value.

def is_left_hand_raised(landmarks):
    """
    Mirrored fix: MediaPipe RIGHT is User's REAL LEFT.
    Left wrist is physically higher (smaller Y) than left shoulder.
    """
    real_left_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    real_left_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value]
    # Check visibility and Y position
    return (real_left_wrist.visibility > 0.5 and real_left_shoulder.visibility > 0.5 and 
            real_left_wrist.y < real_left_shoulder.y)

def is_right_hand_raised(landmarks):
    """
    Mirrored fix: MediaPipe LEFT is User's REAL RIGHT.
    Right wrist is physically higher (smaller Y) than right shoulder.
    """
    real_right_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    real_right_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value]
    return (real_right_wrist.visibility > 0.5 and real_right_shoulder.visibility > 0.5 and 
            real_right_wrist.y < real_right_shoulder.y)

def is_left_leg_raised(landmarks):
    """
    Mirrored fix: MediaPipe RIGHT is User's REAL LEFT.
    Left knee is significantly higher than right knee.
    """
    real_left_knee = landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value]
    real_right_knee = landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value]
    # We require both knees to be visible
    if real_left_knee.visibility > 0.5 and real_right_knee.visibility > 0.5:
        # A margin of 0.05 ensures it's intentionally raised, not just shifted
        return real_left_knee.y < (real_right_knee.y - 0.05)
    return False

def is_right_leg_raised(landmarks):
    """
    Mirrored fix: MediaPipe LEFT is User's REAL RIGHT.
    Right knee is significantly higher than left knee.
    """
    real_left_knee = landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value]
    real_right_knee = landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value]
    if real_left_knee.visibility > 0.5 and real_right_knee.visibility > 0.5:
        return real_right_knee.y < (real_left_knee.y - 0.05)
    return False

def is_sitting(landmarks):
    """
    Checks if the person is sitting.
    A simple geometric rule: if the hips and knees are at roughly the same height (thighs are horizontal),
    the person is likely sitting.
    """
    left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
    right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
    left_knee = landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value]
    right_knee = landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value]
    
    if (left_hip.visibility > 0.5 and right_hip.visibility > 0.5 and 
        left_knee.visibility > 0.5 and right_knee.visibility > 0.5):
        
        avg_hip_y = (left_hip.y + right_hip.y) / 2.0
        avg_knee_y = (left_knee.y + right_knee.y) / 2.0
        
        # If the vertical distance between hips and knees is very small (< 0.15 of frame height), they are sitting.
        if abs(avg_hip_y - avg_knee_y) < 0.15:
            return True
    return False

def get_head_orientation(landmarks):
    """
    Calculates head orientation (Up, Down, Left, Right, Forward) using 
    Nose and Ears with geometric thresholds.
    """
    nose = landmarks[mp_pose.PoseLandmark.NOSE.value]
    left_ear = landmarks[mp_pose.PoseLandmark.LEFT_EAR.value]
    right_ear = landmarks[mp_pose.PoseLandmark.RIGHT_EAR.value]
    
    # Check visibility
    if nose.visibility < 0.5 or left_ear.visibility < 0.5 or right_ear.visibility < 0.5:
        return "Head Unknown"
        
    # Horizontal checking (Left / Right)
    left_dist = abs(nose.x - left_ear.x)
    right_dist = abs(nose.x - right_ear.x)
    
    # Mirrored fix:
    # If nose is closer to LEFT ear -> Head Right
    if left_dist / (right_dist + 1e-6) < 0.4:
        return "Head Right"
    # If nose is closer to RIGHT ear -> Head Left
    if right_dist / (left_dist + 1e-6) < 0.4:
        return "Head Left"
        
    # Vertical checking (Up / Down)
    ear_y_avg = (left_ear.y + right_ear.y) / 2.0
    
    # If nose is physically higher (smaller Y) than ears -> Head Up
    if nose.y < (ear_y_avg - 0.015):
        return "Head Up"
        
    # If nose is significantly lower than ears -> Head Down
    if nose.y > (ear_y_avg + 0.065):
        return "Head Down"
        
    return "Head Forward"

def detect_gesture(landmarks):
    """
    Aggregates modular gesture rules into a final classification string.
    Priority matters: 'Both Hands Raised' overrides individual hands.
    Returns: label (string), matched_rule (boolean for certainty)
    """
    if not landmarks:
        return "No Person Detected", False
        
    l_hand = is_left_hand_raised(landmarks)
    r_hand = is_right_hand_raised(landmarks)
    l_leg = is_left_leg_raised(landmarks)
    r_leg = is_right_leg_raised(landmarks)
    sitting = is_sitting(landmarks)
    
    # Check Combinations & Overrides
    if l_hand and r_hand:
        return "Both Hands Raised", True
    if l_hand:
        return "Left Hand Raised", True
    if r_hand:
        return "Right Hand Raised", True
        
    if l_leg:
        return "Left Leg Raised", True
    if r_leg:
        return "Right Leg Raised", True
        
    if sitting:
        return "Sitting", True
        
    # Default fallback if landmarks are visible but no rules are triggered
    # Check if we at least see the upper body reasonably well
    left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    if left_shoulder.visibility > 0.5:
        return "Standing", True
        
    return "No Clear Gesture", False
