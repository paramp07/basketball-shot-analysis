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
def _to_tuple(arr: np.ndarray, conf: float = 1.0):
    return (float(arr[0]), float(arr[1]), float(conf))

def _head_proxy(shoulder: np.ndarray, hip: np.ndarray):
    """Estimate head above shoulder using shoulder-hip vector."""
    v = shoulder - hip
    return shoulder + np.array([0.0, -0.9 * np.linalg.norm(v)])

# -------------------- Frame Pose Extraction --------------------
def extract_frame_pose(frame):
    """Extract pose for a single frame, returns dict of tuples (x, y, conf)."""
    global _pose_detector
    if _pose_detector is None:
        raise RuntimeError("Pose detector not initialized. Call init_pose() first.")

    keypoints = extract_pose_keypoints(_pose_detector, frame)
    if keypoints is None:
        return None

    shoulder = keypoints.get('shoulder')
    elbow = keypoints.get('elbow')
    wrist = keypoints.get('wrist')
    hip = keypoints.get('hip')
    knee = keypoints.get('knee')
    ankle = keypoints.get('ankle')

    if any(p is None for p in [shoulder, elbow, wrist, hip, knee, ankle]):
        return None

    head = _head_proxy(shoulder, hip)

    return {
        'wrist': _to_tuple(wrist),
        'elbow': _to_tuple(elbow),
        'shoulder': _to_tuple(shoulder),
        'hip': _to_tuple(hip),
        'knee': _to_tuple(knee),
        'ankle': _to_tuple(ankle),
        'head': _to_tuple(head)
    }

# # -------------------- Example Usage --------------------
# if __name__ == "__main__":
#     video_path = r"data\videos\sample_video.mp4"
#     init_pose()
#     os.makedirs("data", exist_ok=True)

#     cap = cv2.VideoCapture(video_path)
#     pose_sequence = []
#     frame_idx = 0

#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             break

#         frame_pose = extract_frame_pose(frame)

#         pose_sequence.append({
#             "frame": frame_idx,
#             "pose": frame_pose  # None if no pose detected
#         })

#         frame_idx += 1

#         # Optional display
#         cv2.imshow("Frame", frame)
#         if cv2.waitKey(1) & 0xFF == 27:
#             break

#     cap.release()
#     cv2.destroyAllWindows()

#     # Save to JSON
#     with open("data/pose_sequence.json", "w") as f:
#         json.dump(pose_sequence, f, indent=2)

#     print(f"Saved {len(pose_sequence)} frames to data/pose_sequence.json")
