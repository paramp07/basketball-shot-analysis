"""Pose estimation and joint extraction module.

Extracts body joint keypoints (wrist, elbow, shoulder, hip, knee, ankle, head)
from video frames using MediaPipe pose estimation.

Returns a dictionary with keypoint coordinates in pixel space.
"""

from typing import Optional, Dict, Tuple
import numpy as np

try:
	from src.utils import extract_pose_keypoints
except ImportError:
	# Fallback: provide a no-op extractor that returns None
	def extract_pose_keypoints(pose, frame):
		return None


def _to_tuple(arr: np.ndarray, conf: float = 1.0) -> Tuple[float, float, float]:
	return (float(arr[0]), float(arr[1]), float(conf))


def _head_proxy(shoulder: np.ndarray, hip: np.ndarray) -> np.ndarray:
	"""Estimate a head point above the shoulders using shoulder-hip vector."""
	# vector from hip to shoulder
	v = shoulder - hip
	# place head a bit above shoulder (scale factor)
	head = shoulder + np.array([0.0, -0.9 * np.linalg.norm(v)])
	return head


def extract_pose(frame, pose=None) -> Optional[Dict[str, Tuple[float, float, float]]]:
	"""Extract keypoints from `frame` using provided MediaPipe Pose solution.

	Args:
		frame: BGR image frame (numpy array)
		pose: MediaPipe mp.solutions.pose.Pose instance (required for pose extraction)

	Returns:
		Dict with keys: wrist, elbow, shoulder, hip, knee, ankle, head
		Each value is a tuple `(x, y, conf)` in pixel coordinates.
		Returns None if no pose could be extracted or pose solution is None.
	"""
	if pose is None:
		return None

	pose_keypoints = extract_pose_keypoints(pose, frame)
	if pose_keypoints is None:
		return None

	# pose_keypoints contains numpy arrays for shoulder, elbow, wrist, hip, knee, ankle
	shoulder = pose_keypoints.get('shoulder')
	elbow = pose_keypoints.get('elbow')
	wrist = pose_keypoints.get('wrist')
	hip = pose_keypoints.get('hip')
	knee = pose_keypoints.get('knee')
	ankle = pose_keypoints.get('ankle')

	# Basic validation
	if any(p is None for p in [shoulder, elbow, wrist, hip, knee, ankle]):
		return None

	head_pt = _head_proxy(shoulder, hip)

	return {
		'wrist': _to_tuple(wrist, 1.0),
		'elbow': _to_tuple(elbow, 1.0),
		'shoulder': _to_tuple(shoulder, 1.0),
		'hip': _to_tuple(hip, 1.0),
		'knee': _to_tuple(knee, 1.0),
		'ankle': _to_tuple(ankle, 1.0),
		'head': _to_tuple(head_pt, 1.0),
	}


__all__ = ['extract_pose']
