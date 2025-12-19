import cv2
import numpy as np
import mediapipe as mp

# -------------------- MediaPipe Pose Init --------------------
mp_pose = mp.solutions.pose

def mediapipe_pose_init():
    """
    Initialize MediaPipe Pose (Windows-stable).
    Call ONCE at startup.
    """
    return mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

# -------------------- Pose Extraction --------------------
def extract_pose_keypoints(pose, frame):
    """
    Extract pose keypoints from a BGR frame.

    Returns:
        dict with keys:
        'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
        'left_knee', 'right_knee', 'left_ankle', 'right_ankle',
        'nose' (for head estimation)
        Each value is np.array([x, y]) in pixel coordinates,
        or None if landmark not detected.
    """
    if pose is None:
        return None

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)

    if result is None or result.pose_landmarks is None:
        return None

    landmarks = result.pose_landmarks.landmark
    h, w = frame.shape[:2]

    def to_xy(idx):
        lm = landmarks[idx]
        return np.array([lm.x * w, lm.y * h], dtype=float)

    idx = mp_pose.PoseLandmark

    pose_dict = {
        "left_shoulder": to_xy(idx.LEFT_SHOULDER),
        "right_shoulder": to_xy(idx.RIGHT_SHOULDER),
        "left_elbow": to_xy(idx.LEFT_ELBOW),
        "right_elbow": to_xy(idx.RIGHT_ELBOW),
        "left_wrist": to_xy(idx.LEFT_WRIST),
        "right_wrist": to_xy(idx.RIGHT_WRIST),
        "left_hip": to_xy(idx.LEFT_HIP),
        "right_hip": to_xy(idx.RIGHT_HIP),
        "left_knee": to_xy(idx.LEFT_KNEE),
        "right_knee": to_xy(idx.RIGHT_KNEE),
        "left_ankle": to_xy(idx.LEFT_ANKLE),
        "right_ankle": to_xy(idx.RIGHT_ANKLE),
        "nose": to_xy(idx.NOSE)
    }

    return pose_dict
# -------------------- Pose Normalization --------------------
def normalize_pose(pose):
    """
    Normalize pose relative to hip-shoulder distance.
    """
    if pose is None:
        return None

    shoulder = pose.get("shoulder")
    hip = pose.get("hip")

    if shoulder is None or hip is None:
        return pose

    scale = np.linalg.norm(shoulder - hip)
    if scale == 0:
        return pose

    center = (shoulder + hip) / 2
    return {k: (v - center) / scale for k, v in pose.items()}

# -------------------- Geometry Utilities --------------------
def calculate_angle(a, b, c):
    """
    Calculate angle (degrees) formed at point b by points a-b-c.
    """
    ba = a - b
    bc = c - b

    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom == 0:
        return 0.0

    cosine_angle = np.dot(ba, bc) / denom
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    angle = np.arccos(cosine_angle)

    return round(np.degrees(angle), 2)

def get_angles_from_pose(pose):
    """
    Return elbow and knee angles from pose.
    """
    try:
        elbow_angle = calculate_angle(
            pose["shoulder"],
            pose["elbow"],
            pose["wrist"]
        )
        knee_angle = calculate_angle(
            pose["hip"],
            pose["knee"],
            pose["ankle"]
        )
        return elbow_angle, knee_angle
    except Exception:
        return None, None

def distance(p1, p2):
    """
    Euclidean distance between two points.
    """
    return float(np.linalg.norm(np.array(p2) - np.array(p1)))
