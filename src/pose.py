"""
pose.py

Extracts body joint keypoints (wrist, elbow, shoulder, hip, knee, ankle, head)
from video frames using MediaPipe pose estimation.

Outputs pose per frame in pixel coordinates as tuples (x, y, confidence)
and saves the sequence to JSON.
"""

from utils import mediapipe_pose_init, extract_pose_keypoints
import cv2
import json
import numpy as np
import os

# -------------------- Initialization --------------------
_pose_detector = None

def init_pose():
    """Initialize MediaPipe Pose detector."""
    global _pose_detector
    if _pose_detector is None:
        _pose_detector = mediapipe_pose_init()
    return _pose_detector

# -------------------- Helpers --------------------
# def _to_tuple(arr: np.ndarray, conf: float = 1.0):
#     return (float(arr[0]), float(arr[1]), float(conf))
def _to_tuple(point):
    """Convert point (x, y, conf) to tuple, or None if missing."""
    if point is None:
        return None
    return tuple(point)

def safe_average(p1, p2):
    """Return elementwise average of two points, or None if either is None."""
    if p1 is None or p2 is None:
        return None
    return tuple((a + b)/2 for a, b in zip(p1, p2))

def _head_proxy(shoulder: np.ndarray, hip: np.ndarray):
    """Estimate head above shoulder using shoulder-hip vector."""
    v = shoulder - hip
    return shoulder + np.array([0.0, -0.9 * np.linalg.norm(v)])

# -------------------- Frame Pose Extraction --------------------
def extract_frame_pose(frame):
    """Extract full-body pose for a single frame, returns dict of tuples (x, y, conf)."""
    global _pose_detector
    if _pose_detector is None:
        raise RuntimeError("Pose detector not initialized. Call init_pose() first.")

    # Extract keypoints using your utility function
    keypoints = extract_pose_keypoints(_pose_detector, frame)
    if keypoints is None:
        return None

    # Map expected joints
    left_shoulder = keypoints.get('left_shoulder')
    right_shoulder = keypoints.get('right_shoulder')
    left_elbow = keypoints.get('left_elbow')
    right_elbow = keypoints.get('right_elbow')
    left_wrist = keypoints.get('left_wrist')
    right_wrist = keypoints.get('right_wrist')
    left_hip = keypoints.get('left_hip')
    right_hip = keypoints.get('right_hip')
    left_knee = keypoints.get('left_knee')
    right_knee = keypoints.get('right_knee')
    left_ankle = keypoints.get('left_ankle')
    right_ankle = keypoints.get('right_ankle')

    # Estimate head: try nose first if available, else shoulder/hip midpoint
    nose = keypoints.get('nose')
    if nose is not None:
        head = nose
    else:
        head = safe_average(safe_average(left_shoulder, right_shoulder),
                            safe_average(left_hip, right_hip))

    return {
        'left_wrist': _to_tuple(left_wrist),
        'right_wrist': _to_tuple(right_wrist),
        'left_elbow': _to_tuple(left_elbow),
        'right_elbow': _to_tuple(right_elbow),
        'left_shoulder': _to_tuple(left_shoulder),
        'right_shoulder': _to_tuple(right_shoulder),
        'left_hip': _to_tuple(left_hip),
        'right_hip': _to_tuple(right_hip),
        'left_knee': _to_tuple(left_knee),
        'right_knee': _to_tuple(right_knee),
        'left_ankle': _to_tuple(left_ankle),
        'right_ankle': _to_tuple(right_ankle),
        'head': _to_tuple(head)
    }

# -------------------- Example Usage --------------------
if __name__ == "__main__":
    video_path = r"data\videos\sample_video.mp4"
    init_pose()
    os.makedirs("data", exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    pose_sequence = []
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_pose = extract_frame_pose(frame)

        pose_sequence.append({
            "frame": frame_idx,
            "pose": frame_pose  # None if no pose detected
        })

        frame_idx += 1

        # Optional display
        cv2.imshow("Frame", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    # Save to JSON
    with open("data/pose_sequence.json", "w") as f:
        json.dump(pose_sequence, f, indent=2)

    print(f"Saved {len(pose_sequence)} frames to data/pose_sequence.json")
