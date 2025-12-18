
"""Ball trajectory helpers and shot segmentation utilities.

This module provides small, self-contained helpers used by the
analysis pipeline to accumulate ball centers from detections,
smooth the resulting trajectory, estimate instantaneous
velocities, and segment the trajectory into candidate shot
windows (a short upward motion followed by downward travel).

Coordinate system: frames are assumed to be image coordinates
with origin at top-left (y increases downwards). Thus "moving up"
means decreasing y values.

Functions:
- `add_detection(trajectory, bbox, frame_idx)` — append center point.
- `smooth_trajectory(trajectory, window=5)` — moving-average smoothing.
- `compute_velocities(trajectory, fps=30)` — add vx, vy, speed to points.
- `is_moving_up(trajectory, lookback=3, vy_thresh=-2.0)` — boolean.
- `segment_shots(trajectory, min_frames=4)` — returns list of shot dicts.
"""

from typing import List, Dict, Optional
import numpy as np


def add_detection(trajectory: List[Dict], bbox: List[int], frame_idx: int) -> None:
	"""Append a detection's center (x,y) and frame index to trajectory list.

	bbox is expected as [xmin, ymin, xmax, ymax] in pixel coords.
	The function mutates the provided `trajectory` list in-place.
	"""
	xmin, ymin, xmax, ymax = bbox
	cx = (xmin + xmax) / 2.0
	cy = (ymin + ymax) / 2.0
	trajectory.append({"frame": int(frame_idx), "x": float(cx), "y": float(cy)})


def smooth_trajectory(trajectory: List[Dict], window: int = 5) -> List[Dict]:
	"""Return a new trajectory list smoothed by a moving average.

	The returned items keep the original 'frame' values but replace
	'x' and 'y' with smoothed coordinates.
	"""
	if not trajectory:
		return []

	xs = np.array([p["x"] for p in trajectory], dtype=float)
	ys = np.array([p["y"] for p in trajectory], dtype=float)

	if window <= 1:
		return [p.copy() for p in trajectory]

	def moving_avg(arr, w):
		# use convolution with 'same' mode so output length matches input
		if w <= 1:
			return arr.astype(float)
		kernel = np.ones(w, dtype=float) / float(w)
		return np.convolve(arr, kernel, mode='same')

	xs_s = moving_avg(xs, window)
	ys_s = moving_avg(ys, window)

	smoothed = []
	for i, p in enumerate(trajectory):
		smoothed.append({"frame": p["frame"], "x": float(xs_s[i]), "y": float(ys_s[i])})
	return smoothed


def compute_velocities(trajectory: List[Dict], fps: float = 30.0) -> List[Dict]:
	"""Compute per-point velocities (vx, vy) and speed and return new list.

	Velocities are computed as finite differences between consecutive
	frames. Each returned dict contains keys: frame, x, y, vx, vy, speed.
	If only one point is present, vx/vy/speed are None.
	"""
	if not trajectory:
		return []

	out = []
	for i, p in enumerate(trajectory):
		entry = {"frame": p["frame"], "x": p["x"], "y": p["y"]}
		if i == 0:
			entry.update({"vx": None, "vy": None, "speed": None})
		else:
			dt_frames = trajectory[i]["frame"] - trajectory[i - 1]["frame"]
			dt = dt_frames / float(fps) if dt_frames > 0 else 1.0 / fps
			dx = p["x"] - trajectory[i - 1]["x"]
			dy = p["y"] - trajectory[i - 1]["y"]
			vx = dx / dt
			vy = dy / dt
			speed = float(np.hypot(vx, vy))
			entry.update({"vx": float(vx), "vy": float(vy), "speed": float(speed)})
		out.append(entry)
	return out


def is_moving_up(vel_traj: List[Dict], lookback: int = 3, vy_thresh: float = -50.0) -> bool:
	"""Return True if average vertical velocity over last `lookback` points
	indicates upward motion. Note: upward => vy < 0 (image coords).
	"""
	if not vel_traj:
		return False
	recent = [p for p in vel_traj if p.get("vy") is not None]
	if not recent:
		return False
	recent = recent[-lookback:]
	avg_vy = float(np.mean([p["vy"] for p in recent]))
	return avg_vy < vy_thresh


def segment_shots(trajectory: List[Dict], fps: float = 30.0, min_frames: int = 4) -> List[Dict]:
	"""Segment the trajectory into candidate shots.

	Algorithm (simple heuristic):
	- Compute velocities.
	- Find indices where motion transitions from upward (vy < 0)
	  to downward (vy > 0). A shot is a window that starts shortly
	  before the upward motion begins and ends after downward motion
	  stabilizes.

	Returns a list of shot dicts with keys: start_frame, end_frame,
	peak_frame, peak_y, trajectory (slice with velocities).
	"""
	shots = []
	if len(trajectory) < min_frames:
		return shots

	vel = compute_velocities(trajectory, fps=fps)

	# binary up/down mask: -1 up, 0 still, +1 down
	mask = []
	for p in vel:
		vy = p.get("vy")
		if vy is None:
			mask.append(0)
		elif vy < -20.0:
			mask.append(-1)
		elif vy > 20.0:
			mask.append(1)
		else:
			mask.append(0)

	# find transitions from -1 to 1 with reasonable separation
	i = 0
	N = len(mask)
	while i < N:
		# look for upward start
		if mask[i] == -1:
			start = max(0, i - 2)
			# find end: first index after i where mask becomes 1 (down)
			j = i + 1
			while j < N and mask[j] != 1:
				j += 1
			if j < N and (j - start) >= min_frames:
				end = min(N - 1, j + 2)
				segment = vel[start:end + 1]
				# compute peak (min y)
				ys = [s["y"] for s in segment]
				peak_idx = int(np.argmin(ys))
				peak_frame = segment[peak_idx]["frame"]
				peak_y = float(np.min(ys))
				shots.append({
					"start_frame": int(segment[0]["frame"]),
					"end_frame": int(segment[-1]["frame"]),
					"peak_frame": int(peak_frame),
					"peak_y": peak_y,
					"trajectory": segment,
				})
				i = end + 1
				continue
		i += 1

	return shots


__all__ = [
	"add_detection",
	"smooth_trajectory",
	"compute_velocities",
	"is_moving_up",
	"segment_shots",
]

