# Calculate
# Elbow angle @ release
# Wrist angle @ release
# Release height
# Shot line vs hoop
# Knee bend
# Angular velocities
# Balance offset
# Ball release angle

import json

"""
metrics.py

Utilities to compute useful shooting metrics from the JSON outputs:

- Elbow / wrist angles at release
- Release height
- Shot line vs hoop (horizontal offset)
- Ball release angle
- Knee bend (load vs release)

These functions are deliberately stateless and operate on in‑memory
Python data structures loaded from JSON.
"""

from typing import Dict, List, Optional, Tuple
import math

import numpy as np


PoseDict = Dict[str, Optional[List[float]]]


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """
    Compute angle (in degrees) at point b given three 2D points a, b, c.
    Returns 0.0 if any point is invalid or the vectors are degenerate.
    """
    try:
        ba = a - b
        bc = c - b
        denom = np.linalg.norm(ba) * np.linalg.norm(bc)
        if denom == 0:
            return 0.0
        cos_ang = float(np.dot(ba, bc) / denom)
        cos_ang = max(-1.0, min(1.0, cos_ang))
        ang = math.degrees(math.acos(cos_ang))
        return ang
    except Exception:
        return 0.0


def _to_vec(pt: Optional[List[float]]) -> Optional[np.ndarray]:
    if pt is None:
        return None
    if len(pt) < 2:
        return None
    return np.array(pt[:2], dtype=float)


def _select_shooting_side(pose: PoseDict) -> str:
    """
    Heuristic: use the arm with the higher wrist (smaller y in image coords).
    Returns 'left' or 'right'.
    """
    lw = pose.get("left_wrist")
    rw = pose.get("right_wrist")
    if lw is None and rw is None:
        return "right"
    if lw is None:
        return "right"
    if rw is None:
        return "left"
    # y is index 1; smaller y means higher on screen
    return "left" if lw[1] < rw[1] else "right"


def _get_pose_for_frame(pose_sequence: List[Dict], frame_idx: int) -> Optional[PoseDict]:
    """
    Return pose dict for a given frame index from pose_sequence.
    Assumes pose_sequence[i]['frame'] == i, but falls back safely if not.
    """
    if not pose_sequence:
        return None
    if 0 <= frame_idx < len(pose_sequence):
        entry = pose_sequence[frame_idx]
        if entry.get("frame") == frame_idx:
            return entry.get("pose")

    # fallback: linear search (for robustness)
    for entry in pose_sequence:
        if entry.get("frame") == frame_idx:
            return entry.get("pose")
    return None


def _get_position_for_frame(series: List[Dict], frame_idx: int) -> Optional[Tuple[float, float]]:
    """
    Get [x, y] position for a given frame from ball/hoop per‑frame series.
    Each element is expected to be {"frame": int, "position": [x, y] or None}.
    """
    if not series:
        return None
    if 0 <= frame_idx < len(series):
        entry = series[frame_idx]
        if entry.get("frame") == frame_idx:
            pos = entry.get("position")
            if pos is not None:
                return float(pos[0]), float(pos[1])

    # fallback: linear search
    for entry in series:
        if entry.get("frame") == frame_idx:
            pos = entry.get("position")
            if pos is not None:
                return float(pos[0]), float(pos[1])
    return None


# ---------------------------------------------------------------------------
# Elbow / wrist angles at release
# ---------------------------------------------------------------------------

def elbow_and_wrist_angles_at_release(
    pose_sequence: List[Dict],
    shots: List[Dict],
) -> List[Dict]:
    """
    Compute elbow and wrist angles (deg) at release for each shot.

    Returns list of dicts:
        {
          "shot_id": int,
          "elbow_angle": float,
          "wrist_angle": float
        }
    """
    results = []

    for shot in shots:
        shot_id = shot.get("shot_id")
        rel = shot.get("release_frame")
        if rel is None:
            continue

        pose = _get_pose_for_frame(pose_sequence, int(rel))
        if not pose:
            continue

        side = _select_shooting_side(pose)
        shoulder = _to_vec(pose.get(f"{side}_shoulder"))
        elbow = _to_vec(pose.get(f"{side}_elbow"))
        wrist = _to_vec(pose.get(f"{side}_wrist"))
        head = _to_vec(pose.get("head"))

        if shoulder is None or elbow is None or wrist is None:
            continue

        elbow_angle = _angle(shoulder, elbow, wrist)
        # Wrist angle: elbow‑wrist‑head (fallback to elbow‑wrist‑shoulder)
        if head is not None:
            wrist_angle = _angle(elbow, wrist, head)
        else:
            wrist_angle = _angle(elbow, wrist, shoulder)

        results.append(
            {
                "shot_id": shot_id,
                "elbow_angle": elbow_angle,
                "wrist_angle": wrist_angle,
            }
        )

    return results


# ---------------------------------------------------------------------------
# Release height
# ---------------------------------------------------------------------------

def release_height_metrics(
    pose_sequence: List[Dict],
    shots: List[Dict],
) -> List[Dict]:
    """
    Compute release height in pixels and body‑normalized units (0‑1).

    For each shot:
      - absolute_y: wrist y coordinate at release (pixels)
      - normalized: (head_y - wrist_y) / (head_y - ankle_y) if possible
    """
    out = []
    for shot in shots:
        shot_id = shot.get("shot_id")
        rel = shot.get("release_frame")
        if rel is None:
            continue

        pose = _get_pose_for_frame(pose_sequence, int(rel))
        if not pose:
            continue

        side = _select_shooting_side(pose)
        wrist = pose.get(f"{side}_wrist")
        head = pose.get("head")

        # choose ankle of shooting side
        ankle = pose.get(f"{side}_ankle")

        if wrist is None:
            continue

        wrist_y = float(wrist[1])
        abs_y = wrist_y

        normalized = None
        if head is not None and ankle is not None:
            head_y = float(head[1])
            ankle_y = float(ankle[1])
            denom = head_y - ankle_y
            if denom != 0:
                normalized = (head_y - wrist_y) / denom

        out.append(
            {
                "shot_id": shot_id,
                "release_height_px": abs_y,
                "release_height_normalized": normalized,
            }
        )

    return out


# ---------------------------------------------------------------------------
# Ball release angle & shot line vs hoop
# ---------------------------------------------------------------------------

def ball_release_angle_and_line(
    ball_positions: List[Dict],
    hoop_positions: List[Dict],
    shots: List[Dict],
) -> List[Dict]:
    """
    For each shot, compute:
      - release_angle_deg: angle of ball velocity at release
      - line_offset_px: horizontal offset (ball_x - hoop_x) at/near release
    """
    results = []

    for shot in shots:
        shot_id = shot.get("shot_id")
        rel = int(shot.get("release_frame", 0))

        # release angle: use frames rel-1 and rel+1 if available
        f0 = max(0, rel - 1)
        f1 = rel + 1
        p0 = _get_position_for_frame(ball_positions, f0)
        p1 = _get_position_for_frame(ball_positions, f1)

        release_angle = None
        if p0 is not None and p1 is not None:
            dx = p1[0] - p0[0]
            dy = p1[1] - p0[1]
            # image coords: y increases downward, so upward motion has -dy
            release_angle = math.degrees(math.atan2(-dy, dx)) if dx or dy else 0.0

        # line offset: ball_x - hoop_x at/near release
        ball_pos = _get_position_for_frame(ball_positions, rel)
        hoop_pos = _get_position_for_frame(hoop_positions, rel)

        # If missing, search small window around release
        def nearest_pos(series):
            if _get_position_for_frame(series, rel) is not None:
                return _get_position_for_frame(series, rel)
            for offset in range(1, 4):
                for sign in (-1, 1):
                    f = rel + sign * offset
                    if f < 0:
                        continue
                    pos = _get_position_for_frame(series, f)
                    if pos is not None:
                        return pos
            return None

        if ball_pos is None:
            ball_pos = nearest_pos(ball_positions)
        if hoop_pos is None:
            hoop_pos = nearest_pos(hoop_positions)

        line_offset = None
        if ball_pos is not None and hoop_pos is not None:
            line_offset = ball_pos[0] - hoop_pos[0]

        results.append(
            {
                "shot_id": shot_id,
                "release_angle_deg": release_angle,
                "line_offset_px": line_offset,
            }
        )

    return results


# ---------------------------------------------------------------------------
# Knee bend (load vs release)
# ---------------------------------------------------------------------------

def knee_bend_metrics(
    pose_sequence: List[Dict],
    shots: List[Dict],
) -> List[Dict]:
    """
    For each shot, estimate knee angles at:
      - load_frame: last frame before release where ball_in_hand is True
      - release_frame

    Returns per‑shot dicts:
      {
        "shot_id": int,
        "knee_angle_load": float or None,
        "knee_angle_release": float or None,
        "knee_bend_delta": float or None   # load - release (positive = more bend at load)
      }
    """
    out = []

    # Build quick map frame -> ball_in_hand
    ball_in_hand_map = {e.get("frame"): e.get("ball_in_hand") for e in pose_sequence}

    for shot in shots:
        shot_id = shot.get("shot_id")
        rel = int(shot.get("release_frame", 0))

        # Find load frame: last frame < release with ball_in_hand True
        load_frame = None
        for f in range(rel - 1, -1, -1):
            if ball_in_hand_map.get(f):
                load_frame = f
                break

        def knee_angle_at_frame(frame_idx: int) -> Optional[float]:
            pose = _get_pose_for_frame(pose_sequence, frame_idx)
            if not pose:
                return None
            side = _select_shooting_side(pose)
            hip = _to_vec(pose.get(f"{side}_hip"))
            knee = _to_vec(pose.get(f"{side}_knee"))
            ankle = _to_vec(pose.get(f"{side}_ankle"))
            if hip is None or knee is None or ankle is None:
                return None
            return _angle(hip, knee, ankle)

        knee_load = knee_angle_at_frame(load_frame) if load_frame is not None else None
        knee_release = knee_angle_at_frame(rel)

        knee_delta = None
        if knee_load is not None and knee_release is not None:
            knee_delta = knee_load - knee_release

        out.append(
            {
                "shot_id": shot_id,
                "knee_angle_load": knee_load,
                "knee_angle_release": knee_release,
                "knee_bend_delta": knee_delta,
            }
        )

    return out

if __name__ == "__main__":
    with open("data/json/pose_sequence.json") as f:
        pose_sequence = json.load(f)
    with open("data/json/ball_positions.json") as f:
        ball_positions = json.load(f)
    with open("data/json/hoop_positions.json") as f:
        hoop_positions = json.load(f)
    with open("data/json/shots.json") as f:
        shots = json.load(f)
    print(elbow_and_wrist_angles_at_release(pose_sequence, shots))
    print(release_height_metrics(pose_sequence, shots))
    print(ball_release_angle_and_line(ball_positions, hoop_positions, shots))
    print(knee_bend_metrics(pose_sequence, shots))