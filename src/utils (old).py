import cv2
import numpy as np
import tensorflow.compat.v1 as tf
import logging

tf.disable_v2_behavior()

logger = logging.getLogger(__name__)


import mediapipe as mp

mp_pose = mp.solutions.pose

def mediapipe_pose_init():
    """
    Initialize MediaPipe Pose using mp.solutions (Windows-stable).
    """
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    return pose


def extract_pose_keypoints(pose, frame, timestamp_ms=None):
    """Extract a compact pose dictionary from a frame using MediaPipe Solutions Pose.

    Args:
        pose: MediaPipe mp.solutions.pose.Pose instance
        frame: BGR image frame (numpy array)
        timestamp_ms: Optional timestamp (unused, kept for compatibility)

    Returns:
        Dict with keys: 'shoulder','elbow','wrist','hip','knee','ankle' each
        mapped to numpy arrays [x, y] in pixel coordinates. Returns None on failure.
    """
    if pose is None:
        return None

    # Convert BGR->RGB for MediaPipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)
    if result is None or result.pose_landmarks is None or len(result.pose_landmarks) == 0:
        return None
    landmarks = result.pose_landmarks.landmark
    h, w = frame.shape[:2]

    def to_xy(idx):
        lm = landmarks[idx]
        return np.array([lm.x * w, lm.y * h], dtype=float)

    # MediaPipe landmark indices
    idx = {
        'left_shoulder': mp_pose.PoseLandmark.LEFT_SHOULDER,
        'right_shoulder': mp_pose.PoseLandmark.RIGHT_SHOULDER,
        'left_elbow': mp_pose.PoseLandmark.LEFT_ELBOW,
        'right_elbow': mp_pose.PoseLandmark.RIGHT_ELBOW,
        'left_wrist': mp_pose.PoseLandmark.LEFT_WRIST,
        'right_wrist': mp_pose.PoseLandmark.RIGHT_WRIST,
        'left_hip': mp_pose.PoseLandmark.LEFT_HIP,
        'right_hip': mp_pose.PoseLandmark.RIGHT_HIP,
        'left_knee': mp_pose.PoseLandmark.LEFT_KNEE,
        'right_knee': mp_pose.PoseLandmark.RIGHT_KNEE,
        'left_ankle': mp_pose.PoseLandmark.LEFT_ANKLE,
        'right_ankle': mp_pose.PoseLandmark.RIGHT_ANKLE,
    }

    ls, rs = to_xy(idx['left_shoulder']), to_xy(idx['right_shoulder'])
    le, re = to_xy(idx['left_elbow']), to_xy(idx['right_elbow'])
    lw, rw = to_xy(idx['left_wrist']), to_xy(idx['right_wrist'])
    lhip, rhip = to_xy(idx['left_hip']), to_xy(idx['right_hip'])
    lk, rk = to_xy(idx['left_knee']), to_xy(idx['right_knee'])
    la, ra = to_xy(idx['left_ankle']), to_xy(idx['right_ankle'])

    # Choose shooting arm (higher wrist = smaller y)
    use_left = lw[1] < rw[1]

    if use_left:
        pose_dict = {
            'shoulder': ls,
            'elbow': le,
            'wrist': lw,
            'hip': lhip,
            'knee': lk,
            'ankle': la,
        }
    else:
        pose_dict = {
            'shoulder': rs,
            'elbow': re,
            'wrist': rw,
            'hip': rhip,
            'knee': rk,
            'ankle': ra,
        }

    return pose_dict



def normalize_pose(pose):
    """Normalize pose relative to hip-shoulder distance."""
    if pose is None:
        return None

    shoulder = pose.get('shoulder')
    hip = pose.get('hip')

    if shoulder is None or hip is None:
        return pose

    scale = np.linalg.norm(shoulder - hip)
    center = (shoulder + hip) / 2

    if scale == 0:
        return pose

    return {k: (v - center) / scale for k, v in pose.items()}


def tensorflow_init():
    """Initialize and load the TensorFlow frozen inference graph model."""
    MODEL_NAME = 'model'
    PATH_TO_CKPT = MODEL_NAME + '/frozen_inference_graph.pb'

    detection_graph = tf.Graph()
    with detection_graph.as_default():
        od_graph_def = tf.GraphDef()
        with tf.gfile.GFile(PATH_TO_CKPT, 'rb') as fid:
            serialized_graph = fid.read()
            od_graph_def.ParseFromString(serialized_graph)
            tf.import_graph_def(od_graph_def, name='')

    image_tensor = detection_graph.get_tensor_by_name('image_tensor:0')
    boxes = detection_graph.get_tensor_by_name('detection_boxes:0')
    scores = detection_graph.get_tensor_by_name('detection_scores:0')
    classes = detection_graph.get_tensor_by_name('detection_classes:0')
    num_detections = detection_graph.get_tensor_by_name('num_detections:0')

    return detection_graph, image_tensor, boxes, scores, classes, num_detections


def detect_objects(frame, sess, image_tensor, boxes, scores, classes, num_detections, height, width):
    """
    Run object detection on a frame and return detected objects.

    Returns:
        list of dicts with keys: 'class', 'confidence', 'center', 'box', 'bbox_coords'
    """
    frame_expanded = np.expand_dims(frame, axis=0)
    (boxes_out, scores_out, classes_out, num_detections_out) = sess.run(
        [boxes, scores, classes, num_detections],
        feed_dict={image_tensor: frame_expanded})

    detections = []

    for i, box in enumerate(boxes_out[0]):
        if scores_out[0][i] > 0.5:
            ymin = int((box[0] * height))
            xmin = int((box[1] * width))
            ymax = int((box[2] * height))
            xmax = int((box[3] * width))
            xCoor = int(np.mean([xmin, xmax]))
            yCoor = int(np.mean([ymin, ymax]))

            obj_class = int(classes_out[0][i])
            confidence = float(scores_out[0][i])

            detections.append({
                'class': obj_class,  # 1 = basketball, 2 = hoop
                'confidence': confidence,
                'center': (xCoor, yCoor),
                'box': (xmin, ymin, xmax, ymax),
                'bbox_coords': {
                    'xmin': xmin,
                    'ymin': ymin,
                    'xmax': xmax,
                    'ymax': ymax
                }
            })

    return detections


def calculateAngle(a, b, c):
    """Calculate angle between three points (in degrees)."""
    ba = a - b
    bc = c - b
    # Guard against division by zero
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc))
    if denom == 0:
        return 0.0
    cosine_angle = np.dot(ba, bc) / denom
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    angle = np.arccos(cosine_angle)
    return round(np.degrees(angle), 2)


def get_angles_from_pose(pose):
    """Calculate elbow and knee angles from pose keypoints."""
    try:
        elbow_angle = calculateAngle(
            pose['shoulder'],
            pose['elbow'],
            pose['wrist']
        )
        knee_angle = calculateAngle(
            pose['hip'],
            pose['knee'],
            pose['ankle']
        )
        return elbow_angle, knee_angle
    except Exception:
        return 370, 370  # Default values if calculation fails


def distance(point1, point2):
    """Calculate Euclidean distance between two points."""
    return float(np.linalg.norm(np.array(point2) - np.array(point1)))

