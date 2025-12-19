"""
auto_world.py

Attempt to automatically estimate court homography (image -> court plane)
by detecting the four outer court corners using line detection.

Algorithm (heuristic, works best on clear, static court views):
- Edge detection (Canny) + HoughLinesP to find prominent lines.
- Separate roughly horizontal vs. vertical lines by angle.
- Keep the longest two in each group (top/bottom, left/right).
- Intersect them to get 4 corners in image space:
    bottom-left, bottom-right, top-right, top-left.
- Compute homography to a 28m x 15m court and overlay the plane.

If detection fails, it raises a RuntimeError; you can then fall back
to manual selection (see 3d_world.py).
"""

import cv2
import numpy as np

VIDEO_PATH = r"data\videos\sample_video.mp4"

# Court dimensions (meters)
COURT_WIDTH = 15.0
COURT_LENGTH = 28.0


# -------------------------- Line / Geometry Helpers --------------------------
def line_from_points(p1, p2):
    """Return line in ax + by + c = 0 form given two points."""
    x1, y1 = p1
    x2, y2 = p2
    a = y1 - y2
    b = x2 - x1
    c = x1 * y2 - x2 * y1
    return a, b, c


def intersection(l1, l2):
    """Intersection point of two lines in ax + by + c = 0 form. Returns (x, y) or None."""
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    denom = a1 * b2 - a2 * b1
    if abs(denom) < 1e-6:
        return None
    x = (b1 * c2 - b2 * c1) / denom
    y = (c1 * a2 - c2 * a1) / denom
    return (x, y)


def detect_court_corners(frame):
    """
    Detect four court corners (bottom-left, bottom-right, top-right, top-left)
    using Hough line detection.
    Returns a list of 4 (x, y) tuples or raises RuntimeError on failure.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=80,
                            minLineLength=150, maxLineGap=20)
    if lines is None:
        raise RuntimeError("No lines detected for homography.")

    horizontals = []
    verticals = []
    for l in lines[:, 0, :]:
        x1, y1, x2, y2 = l
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0 and dy == 0:
            continue
        angle = np.arctan2(dy, dx)
        length = np.hypot(dx, dy)
        # normalize angle to [0, pi)
        if angle < 0:
            angle += np.pi
        # near horizontal
        if angle < np.pi / 6 or angle > 5 * np.pi / 6:
            horizontals.append((length, (x1, y1, x2, y2)))
        # near vertical
        elif abs(angle - np.pi / 2) < np.pi / 6:
            verticals.append((length, (x1, y1, x2, y2)))

    horizontals.sort(reverse=True)
    verticals.sort(reverse=True)

    if len(horizontals) < 2 or len(verticals) < 2:
        raise RuntimeError("Not enough horizontal/vertical lines to find court corners.")

    # pick two longest horizontals and verticals
    horiz_lines = horizontals[:2]
    vert_lines = verticals[:2]

    # choose top vs bottom by y (smaller y -> top)
    horiz_lines = sorted(horiz_lines, key=lambda item: min(item[1][1], item[1][3]))
    top_line_pts = horiz_lines[0][1]
    bottom_line_pts = horiz_lines[1][1]

    # choose left vs right by x (smaller x -> left)
    vert_lines = sorted(vert_lines, key=lambda item: min(item[1][0], item[1][2]))
    left_line_pts = vert_lines[0][1]
    right_line_pts = vert_lines[1][1]

    top_line = line_from_points((top_line_pts[0], top_line_pts[1]),
                                (top_line_pts[2], top_line_pts[3]))
    bottom_line = line_from_points((bottom_line_pts[0], bottom_line_pts[1]),
                                   (bottom_line_pts[2], bottom_line_pts[3]))
    left_line = line_from_points((left_line_pts[0], left_line_pts[1]),
                                 (left_line_pts[2], left_line_pts[3]))
    right_line = line_from_points((right_line_pts[0], right_line_pts[1]),
                                  (right_line_pts[2], right_line_pts[3]))

    bl = intersection(bottom_line, left_line)
    br = intersection(bottom_line, right_line)
    tr = intersection(top_line, right_line)
    tl = intersection(top_line, left_line)

    corners = [bl, br, tr, tl]
    if any(pt is None for pt in corners):
        raise RuntimeError("Failed to intersect lines for corners.")

    return corners


# ------------------------------ Main routine ------------------------------
def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError("Failed to open video")

    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Cannot read first frame")

    # Auto-detect corners
    corners = detect_court_corners(frame)
    print("Detected corners (bl, br, tr, tl):", corners)

    pts_src = np.array(corners, dtype=np.float32)
    pts_dst = np.array([
        [0, 0],
        [COURT_LENGTH, 0],
        [COURT_LENGTH, COURT_WIDTH],
        [0, COURT_WIDTH]
    ], dtype=np.float32)

    H, _ = cv2.findHomography(pts_src, pts_dst)
    print("Homography matrix:\n", H)

    out_video = cv2.VideoWriter(
        "court_overlay_auto.mp4",
        cv2.VideoWriter_fourcc(*"mp4v"),
        cap.get(cv2.CAP_PROP_FPS),
        (frame.shape[1], frame.shape[0])
    )

    # visualize overlay
    court_quad = np.array(corners, np.int32).reshape((-1, 1, 2))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        overlay = frame.copy()
        cv2.fillPoly(overlay, [court_quad], color=(100, 100, 100))
        alpha = 0.6
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        # Example: transform center point to world coords
        ball_pixel = np.array([[frame.shape[1] // 2, frame.shape[0] // 2]], dtype=np.float32)
        ball_world = cv2.perspectiveTransform(ball_pixel[None, :, :], H)
        X, Y = ball_world[0, 0]
        cv2.putText(frame, f"X={X:.2f}m Y={Y:.2f}m", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.circle(frame, tuple(ball_pixel[0].astype(int)), 8, (0, 0, 255), -1)

        cv2.imshow("Auto Court Overlay", frame)
        out_video.write(frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    out_video.release()
    cv2.destroyAllWindows()
    print("Saved video with auto court overlay as 'court_overlay_auto.mp4'")


if __name__ == "__main__":
    main()


