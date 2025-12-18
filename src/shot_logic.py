"""Shot logic state machine.

This module provides a small stateful helper to convert per-frame
ball detections + hoop location (and optional pose-based "ball in
hand" flag) into discrete shot events. It decides when a shot
starts, when the ball is released, and when the shot finishes with
`SCORE` or `MISS`.

API
---
- `ShotManager()` - create manager instance
- `update(ball_center, ball_bbox_y, hoop_bbox, ball_in_hand, frame_idx)` -
   call per frame; returns a dict with shot flags and result when finished.
- `get_completed_shots()` - list of finished shots recorded by manager

Notes
-----
- Coordinates use image convention (y increases downward). "Moving up"
  corresponds to smaller y values.
- Hoop bbox is expected as dict with keys `xmin, ymin, xmax, ymax` or None.
"""

from typing import Optional, Tuple, Dict, List
import math


def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class ShotManager:
    """Stateful shot detector.

    Example usage:
        mgr = ShotManager()
        for frame_idx, detection in enumerate(frames):
            out = mgr.update(ball_center, ball_bbox_y, hoop_bbox, ball_in_hand, frame_idx)
            if out['shot_finished']:
                print('Shot', out['shot_id'], out['result'])
    """

    def __init__(self, hoop_margin: int = 30, in_hand_thresh: float = 120.0,
                 start_margin: int = 10, end_margin: int = 10, min_shot_frames: int = 1):
        self.hoop_margin = int(hoop_margin)
        self.in_hand_thresh = float(in_hand_thresh)
        # margins used to determine start/end relative to hoop_top
        self.start_margin = int(start_margin)
        self.end_margin = int(end_margin)
        # minimum frames between start and end to avoid 0-length shots
        self.min_shot_frames = int(min_shot_frames)

        # Persistent state
        self.hoop_bbox: Optional[Dict[str, int]] = None
        self.next_shot_id = 1

        self.is_shooting = False
        self.current_shot: Dict = {}
        self.completed_shots: List[Dict] = []

        # last seen ball center (for proximity checks)
        self.prev_ball: Optional[Tuple[float, float]] = None

    def update(self,
               ball_center: Optional[Tuple[float, float]],
               ball_bbox_y: Optional[int],
               hoop_bbox: Optional[Dict[str, int]],
               ball_in_hand: Optional[bool],
               frame_idx: int) -> Dict:
        """Process a frame and update shot state.

        Args:
            ball_center: (x,y) or None if not detected
            ball_bbox_y: y coordinate of top of ball bbox (ymin) or None
            hoop_bbox: {'xmin','ymin','xmax','ymax'} or None
            ball_in_hand: True/False if available (pose-based), else None
            frame_idx: current frame index

        Returns a dict containing:
            shot_active, shot_started, shot_finished, shot_id, result,
            release_frame, end_frame
        """
        shot_started = False
        shot_finished = False
        result = None
        shot_id = None
        release_frame = None
        end_frame = None

        # Update hoop if provided
        if hoop_bbox is not None:
            self.hoop_bbox = {k: int(v) for k, v in hoop_bbox.items()}

        hoop_top = None
        if self.hoop_bbox is not None:
            hoop_top = int(self.hoop_bbox.get('ymin', 0))

        # Helper: are we close to previous ball position?
        proximity_ok = True
        if ball_center is not None and self.prev_ball is not None:
            proximity_ok = (_dist(ball_center, self.prev_ball) < 150.0)

        # Start shooting when ball is detected sufficiently above hoop top
        if (not self.is_shooting) and ball_center is not None and ball_bbox_y is not None and hoop_top is not None:
            if ball_bbox_y < (hoop_top - self.start_margin):
                # start a new shot
                self.is_shooting = True
                self.current_shot = {
                    'id': self.next_shot_id,
                    'start_frame': int(frame_idx),
                    'balls': [tuple(ball_center)],
                    'release_frame': None,
                    'end_frame': None,
                    'result': None,
                    'hoop_bbox': dict(self.hoop_bbox) if self.hoop_bbox else None,
                    'ball_in_hand_times': 0,
                }
                shot_started = True
                shot_id = self.current_shot['id']
                self.next_shot_id += 1

        # If shooting, update the current shot
        if self.is_shooting:
            shot_id = self.current_shot.get('id')

            if ball_center is not None:
                self.current_shot['balls'].append(tuple(ball_center))

            # detect release: transition from in-hand True -> False
            if ball_in_hand is True:
                # increment in-hand counter
                self.current_shot['ball_in_hand_times'] += 1
            elif ball_in_hand is False:
                # if release_frame not yet set but we previously saw ball in hand
                if self.current_shot.get('release_frame') is None and self.current_shot.get('ball_in_hand_times', 0) > 0:
                    self.current_shot['release_frame'] = int(frame_idx)

            # Check end condition: ball passed sufficiently below hoop level
            if ball_bbox_y is not None and hoop_top is not None:
                if ball_bbox_y > (hoop_top + self.end_margin):
                    # require proximity to avoid unrelated balls
                    if (ball_center is None) or proximity_ok:
                        # ensure shot lasted more than min_shot_frames
                        if int(frame_idx) - int(self.current_shot.get('start_frame', frame_idx)) <= self.min_shot_frames:
                            # don't finish yet; wait for at least min_shot_frames
                            pass
                        else:
                            # determine made/miss
                            made = False
                            if self.hoop_bbox is not None and ball_center is not None:
                                bx = ball_center[0]
                                if bx >= self.hoop_bbox['xmin'] and bx <= self.hoop_bbox['xmax']:
                                    made = True

                            self.current_shot['end_frame'] = int(frame_idx)
                            self.current_shot['result'] = 'SCORE' if made else 'MISS'

                            # finalize
                            self.completed_shots.append(self.current_shot.copy())

                            shot_finished = True
                            result = self.current_shot['result']
                            release_frame = self.current_shot.get('release_frame')
                            end_frame = self.current_shot['end_frame']

                            # reset current shot state
                            self.current_shot = {}
                            self.is_shooting = False

        # update prev ball
        if ball_center is not None:
            self.prev_ball = tuple(ball_center)

        return {
            'shot_active': self.is_shooting,
            'shot_started': shot_started,
            'shot_finished': shot_finished,
            'shot_id': shot_id,
            'result': result,
            'release_frame': release_frame,
            'end_frame': end_frame,
        }

    def get_completed_shots(self) -> List[Dict]:
        return list(self.completed_shots)


__all__ = ['ShotManager']

