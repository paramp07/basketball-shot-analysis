"""Headless pipeline entry-point.

Processes a video headless (no visualization, no metrics) and saves
detections, trajectories and shot events to `data/json/`.

This file intentionally skips plotting and performance metrics.
"""

import os
import sys
import json
import cv2
# Ensure project root is in Python path for imports
# This allows the script to be run from anywhere
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Import pose utilities from src.utils
try:
    from src.utils import mediapipe_pose_init
except Exception:
    def mediapipe_pose_init(*args, **kwargs):
        return None


def main():
    print("Starting batch basketball analysis (headless). Skipping metrics and visualization.")
    video_name = input("Enter video filename (without extension) in data/videos/: ").strip()
    video_path = os.path.join("data", "videos", f"{video_name}.mp4")

    if not os.path.exists(video_path):
        print(f"Error: video not found: {video_path}")
        return

    os.makedirs("data/json", exist_ok=True)
    os.makedirs("data/output", exist_ok=True)

    # Import heavy modules here to avoid top-level side-effects on import
    try:
        from src.detectors import load_frozen_model, detect_ball_and_hoop
        from src.tracking import add_detection
        from src.shot_logic import ShotManager
        from src.pose import extract_frame_pose, init_pose
        print('Imported project modules: detectors, tracking, shot_logic, pose')
    except Exception as e:
        print('Failed to import project modules:', e)
        return

    # Load TF frozen model (returns sess, graph, tensors...)
    try:
        sess, graph, image_tensor, boxes, scores, classes, num_detections = load_frozen_model('models/frozen_inference_graph.pb')
        print('Loaded TensorFlow frozen model: model/frozen_inference_graph.pb')
    except Exception as e:
        print("Failed to load detection model:", e)
        return

    # Initialize MediaPipe Pose solution
    pose = None
    try:
        pose = mediapipe_pose_init()
        if pose is not None:
            print('Initialized MediaPipe Pose solution')
        else:
            print('Warning: MediaPipe Pose initialization returned None. Pose extraction will be disabled.')
    except Exception as e:
        print(f'Warning: Failed to initialize MediaPipe Pose: {e}. Pose extraction will be disabled.')

    init_pose()
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f'Opened video: {video_path} (width={width}, height={height}, fps={fps})')

    # storage (per-frame records so we can align with frames even when no detection)
    ball_positions = []   # list of {"frame": int, "position": [x, y] or None}
    hoop_positions = []   # list of {"frame": int, "position": [x, y] or None}
    shots_recorded = []
    pose_sequence = []

    # tracking helper
    shot_mgr = ShotManager()
    traj = []  # pass to add_detection

    frame_idx = 0
    print('Processing frames...')

    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        dets = detect_ball_and_hoop(frame, sess, image_tensor, boxes, scores, classes, num_detections, conf_thresh=0.4)

        # ball
        ball_center = None
        ball_ymin = None
        ball_record = {"frame": frame_idx, "position": None}
        if dets.get('ball'):
            xmin, ymin, xmax, ymax = dets['ball']['bbox']
            ball_center = ((xmin + xmax) // 2, (ymin + ymax) // 2)
            ball_ymin = int(ymin)
            ball_record["position"] = [int(ball_center[0]), int(ball_center[1])]
            add_detection(traj, [xmin, ymin, xmax, ymax], frame_idx)
        ball_positions.append(ball_record)

        # hoop
        hoop_bbox = None
        hoop_record = {"frame": frame_idx, "position": None}
        if dets.get('hoop'):
            xmin, ymin, xmax, ymax = dets['hoop']['bbox']
            hoop_bbox = {'xmin': int(xmin), 'ymin': int(ymin), 'xmax': int(xmax), 'ymax': int(ymax)}
            hoop_center = ((xmin + xmax) // 2, (ymin + ymax) // 2)
            hoop_record["position"] = [int(hoop_center[0]), int(hoop_center[1])]
        hoop_positions.append(hoop_record)

        # ball in hand and pose extraction
        ball_in_hand = None
        try:
            pose_data = extract_frame_pose(frame)
        
            frame_entry = {"frame": frame_idx, "pose": pose_data}
        
            if pose_data is not None and ball_center is not None:
                # Check which wrist is closer to the ball
                left_wrist = pose_data.get("left_wrist")
                right_wrist = pose_data.get("right_wrist")
                wrist_to_use = None
        
                distances = []
                if left_wrist is not None:
                    lx, ly = left_wrist[:2]  # Only unpack x, y (ignore confidence if present)
                    distances.append(((lx - ball_center[0])**2 + (ly - ball_center[1])**2)**0.5)
                else:
                    distances.append(float('inf'))

                if right_wrist is not None:
                    rx, ry = right_wrist[:2]  # Only unpack x, y (ignore confidence if present)
                    distances.append(((rx - ball_center[0])**2 + (ry - ball_center[1])**2)**0.5)
                else:
                    distances.append(float('inf'))
        
                # Pick the closer wrist; force native bool to avoid numpy.bool_ in JSON
                min_dist = min(distances)
                ball_in_hand = bool(min_dist < 120.0)
        
            # Optionally store ball_in_hand in the frame_entry
            frame_entry["ball_in_hand"] = ball_in_hand
        
            pose_sequence.append(frame_entry)
        
        except Exception as e:
            print(f"Frame {frame_idx} error: {e}")
            # Even if error, store False
            frame_entry = {"frame": frame_idx, "pose": None, "ball_in_hand": False}
            pose_sequence.append(frame_entry)

        out = shot_mgr.update(ball_center, ball_ymin, hoop_bbox, ball_in_hand, frame_idx)
        if out.get('shot_finished'):
            shots_recorded.append({
                'shot_id': out.get('shot_id'),
                'result': out.get('result'),
                'release_frame': out.get('release_frame'),
                'end_frame': out.get('end_frame')
            })

        frame_idx += 1

    # cleanup
    try:
        sess.close()
        print('Closed TensorFlow session')
    except Exception:
        pass
    
    if pose is not None:
        try:
            pose.close()
            print('Closed MediaPipe Pose solution')
        except Exception:
            pass
    
    cap.release()
    print(f'Finished processing. Total frames processed: {frame_idx}')

    # save outputs
    with open('data/json/ball_positions.json', 'w') as f:
        json.dump(ball_positions, f)
    print('Saved data/json/ball_positions.json')
    with open('data/json/hoop_positions.json', 'w') as f:
        json.dump(hoop_positions, f)
    print('Saved data/json/hoop_positions.json')
    with open('data/json/shots.json', 'w') as f:
        json.dump(shots_recorded, f, indent=2)
    print('Saved data/json/shots.json')
    with open('data/json/pose_sequence.json', 'w') as f:
        json.dump(pose_sequence, f, indent=2)
    print('Saved data/json/pose_sequence.json')

    print(f"Saved {len(ball_positions)} ball positions, {len(hoop_positions)} hoop detections, {len(shots_recorded)} shots, and {len(pose_sequence)} pose frames to data/json/")


if __name__ == '__main__':
    main()
 