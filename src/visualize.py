# Optional visuals only

# Ball XY plot

# Hoop overlay

# Orange ball during shot

# Skeleton overlay (optional)


"""
visualize.py

Visualizes basketball shooting data:
- Pose skeleton per frame
- Ball positions
- Hoop positions
- Optional shot highlight

Inputs:
- Video file
- pose_sequence.json
- ball_positions.json
- hoop_positions.json
- shots.json (optional)
"""

import cv2
import json
import numpy as np
import os

# -------------------- Drawing Helpers --------------------
def draw_pose(frame, pose, color=(0, 255, 0), thickness=2):
    """Draw skeleton on a frame using pose dict."""
    if pose is None:
        return frame

    # Map connections for left/right limbs
    connections = [
        ('left_shoulder', 'left_elbow'), ('left_elbow', 'left_wrist'),
        ('right_shoulder', 'right_elbow'), ('right_elbow', 'right_wrist'),
        ('left_hip', 'left_knee'), ('left_knee', 'left_ankle'),
        ('right_hip', 'right_knee'), ('right_knee', 'right_ankle'),
        ('left_shoulder', 'left_hip'), ('right_shoulder', 'right_hip'),
        ('left_shoulder', 'right_shoulder'), ('left_hip', 'right_hip')
    ]

    # Draw lines for connections
    for p1, p2 in connections:
        if pose.get(p1) is not None and pose.get(p2) is not None:
            pt1 = tuple(map(int, pose[p1][:2]))
            pt2 = tuple(map(int, pose[p2][:2]))
            cv2.line(frame, pt1, pt2, color, thickness)

    # Draw head
    if pose.get('head') is not None:
        head_pt = tuple(map(int, pose['head'][:2]))
        cv2.circle(frame, head_pt, 5, (0, 0, 255), -1)

    # Draw joints as small circles
    for joint in pose.values():
        if joint is not None:
            cv2.circle(frame, tuple(map(int, joint[:2])), 4, color, -1)

    return frame


def draw_ball(frame, ball_pos_list, frame_idx, color=(0, 165, 255)):
    """
    Draw ball as a circle at current frame position.

    Supports two formats:
    - Legacy: ball_pos_list[frame_idx] == [x, y]
    - New:    ball_pos_list[frame_idx] == {"frame": int, "position": [x, y] or None}
    """
    if frame_idx >= len(ball_pos_list):
        return frame

    entry = ball_pos_list[frame_idx]

    # New dict-based format
    if isinstance(entry, dict):
        pos = entry.get("position")
    else:
        # Legacy plain [x, y] list
        pos = entry

    if pos:
        cv2.circle(frame, (int(pos[0]), int(pos[1])), 8, color, -1)

    return frame


def draw_hoop(frame, hoop_pos_list, frame_idx, color=(255, 0, 0)):
    """
    Draw hoop position.

    Supports two formats:
    - Legacy: hoop_pos_list[frame_idx] == [x, y]
    - New:    hoop_pos_list[frame_idx] == {"frame": int, "position": [x, y] or None}
    """
    if frame_idx >= len(hoop_pos_list):
        return frame

    entry = hoop_pos_list[frame_idx]

    # New dict-based format
    if isinstance(entry, dict):
        pos = entry.get("position")
    else:
        # Legacy plain [x, y] list
        pos = entry

    if pos:
        cv2.circle(frame, (int(pos[0]), int(pos[1])), 10, color, 2)

    return frame


def highlight_shot(frame, frame_idx, shots, color=(0, 255, 255), alpha=0.2):
    """Highlight frame if it falls within a shot release-end period."""
    if shots is None:
        return frame
    for shot in shots:
        if shot['release_frame'] <= frame_idx <= shot['end_frame']:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), color, -1)
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            break
    return frame

def highlight_ball_shot(frame, frame_idx, ball_positions, color=(0, 165, 0), alpha=0.2):
    """Highlight frame if it falls within a shot release-end period."""
    if ball_positions is None:
        return frame
    # for ball in ball_positions:
    #     if ball['frame'] == frame_idx:
    #         if ball['position'] is not None:
    #             cv2.circle(frame, (int(ball['position'][0]), int(ball['position'][1])), 8, color, -1)
    #             break
    for shot in shots:
        for ball in ball_positions:
            if shot['release_frame'] <= frame_idx <= shot['end_frame'] and ball['frame'] == frame_idx and ball['position'] is not None:
                cv2.circle(frame, (int(ball['position'][0]), int(ball['position'][1])), 8, color, -1)
                break
    return frame


# -------------------- Main Visualization --------------------
def visualize_video(
    video_path,
    pose_sequence,
    ball_positions=None,
    hoop_positions=None,
    shots=None,
    save_path=None
):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
    else:
        out = None

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Pose overlay
        pose_data = None
        if frame_idx < len(pose_sequence):
            pose_entry = pose_sequence[frame_idx]
            pose_data = pose_entry.get('pose')
        frame = draw_pose(frame, pose_data)

        # Ball overlay
        if ball_positions:
            frame = draw_ball(frame, ball_positions, frame_idx)
            
            

        # Hoop overlay
        if hoop_positions:
            frame = draw_hoop(frame, hoop_positions, frame_idx)

        # Highlight shots
        if shots:
            frame = highlight_shot(frame, frame_idx, shots)
            frame = highlight_ball_shot(frame, frame_idx, ball_positions)

        cv2.imshow("Visualization", frame)
        if out:
            out.write(frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
            break

        frame_idx += 1

    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()
    print(f"Visualization complete. {frame_idx} frames processed.")

    
# -------------------- Example usage --------------------
if __name__ == "__main__":
    import json

    with open("data/json/pose_sequence.json") as f:
        pose_sequence = json.load(f)

    with open("data/json/ball_positions.json") as f:
        ball_positions = json.load(f)

    with open("data/json/hoop_positions.json") as f:
        hoop_positions = json.load(f)

    try:
        with open("data/json/shots.json") as f:
            shots = json.load(f)
    except FileNotFoundError:
        shots = None

    visualize_video(
        "data/videos/sample_video.mp4",
        pose_sequence,
        ball_positions=ball_positions,
        hoop_positions=hoop_positions,
        shots=shots,
        save_path="data/output/annotated_video.mp4"
    )
