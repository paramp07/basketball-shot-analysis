import cv2
import numpy as np

VIDEO_PATH = r"data\videos\sample_video.mp4"

# Court dimensions (meters)
COURT_WIDTH = 15
COURT_LENGTH = 28

# Storage for points
clicked_points = []
zoom_scale = 4  # How much to zoom when holding mouse
zoom_size = 100  # Half-size of zoom window

mouse_pos = (0, 0)
mouse_down = False

def click_event(event, x, y, flags, param):
    """Mouse callback to select 4 points on the video frame."""
    global clicked_points, mouse_pos, mouse_down
    mouse_pos = (x, y)
    if event == cv2.EVENT_LBUTTONDOWN:
        mouse_down = True
    elif event == cv2.EVENT_LBUTTONUP:
        mouse_down = False
        if len(clicked_points) < 4:
            clicked_points.append((x, y))
            print(f"Point {len(clicked_points)}: {x}, {y}")
    elif event == cv2.EVENT_MOUSEMOVE:
        mouse_pos = (x, y)

def get_homography(frame):
    """Interactively select points and compute homography with zoom and crosshair."""
    global clicked_points, mouse_pos, mouse_down
    clicked_points = []

    clone = frame.copy()
    cv2.imshow("Select 4 Court Points", clone)
    cv2.setMouseCallback("Select 4 Court Points", click_event)

    print("Click 4 points in order: bottom-left, bottom-right, top-right, top-left")

    zoom_window_open = False  # Track Zoom window
    zoom_scale = 4
    zoom_size = 100

    while len(clicked_points) < 4:
        display = clone.copy()

        # Draw already clicked points
        for pt in clicked_points:
            cv2.circle(display, pt, 5, (0, 0, 255), -1)

        # Show zoomed-in window if mouse held down
        if mouse_down:
            x, y = mouse_pos
            h, w = frame.shape[:2]

            # Crop area around mouse
            x1 = max(0, x - zoom_size)
            y1 = max(0, y - zoom_size)
            x2 = min(w, x + zoom_size)
            y2 = min(h, y + zoom_size)
            zoom_crop = display[y1:y2, x1:x2]

            # Draw crosshair in the zoom crop
            cx, cy = (x - x1, y - y1)
            cv2.line(zoom_crop, (cx, 0), (cx, zoom_crop.shape[0]-1), (0,255,0), 1)
            cv2.line(zoom_crop, (0, cy), (zoom_crop.shape[1]-1, cy), (0,255,0), 1)

            zoom_resized = cv2.resize(
                zoom_crop,
                ((x2-x1)*zoom_scale, (y2-y1)*zoom_scale),
                interpolation=cv2.INTER_NEAREST
            )
            cv2.imshow("Zoom", zoom_resized)
            zoom_window_open = True
        else:
            if zoom_window_open:
                cv2.destroyWindow("Zoom")
                zoom_window_open = False

        cv2.imshow("Select 4 Court Points", display)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC to quit
            break

    # Cleanup
    cv2.destroyWindow("Select 4 Court Points")
    if zoom_window_open:
        cv2.destroyWindow("Zoom")

    if len(clicked_points) != 4:
        raise RuntimeError("You must select exactly 4 points to compute homography!")

    # Source and destination points
    pts_src = np.array(clicked_points, dtype=np.float32)
    pts_dst = np.array([
        [0, 0],
        [COURT_LENGTH, 0],
        [COURT_LENGTH, COURT_WIDTH],
        [0, COURT_WIDTH]
    ], dtype=np.float32)

    H, _ = cv2.findHomography(pts_src, pts_dst)
    print("Homography matrix computed.")
    return H, pts_src


def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    assert cap.isOpened(), "Failed to open video"

    ret, frame = cap.read()
    if not ret:
        print("Cannot read first frame")
        return

    # Step 1: Get homography interactively
    H, court_quad = get_homography(frame)

    # Step 2: Video writer
    out_video = cv2.VideoWriter(
        "court_overlay.mp4",
        cv2.VideoWriter_fourcc(*"mp4v"),
        cap.get(cv2.CAP_PROP_FPS),
        (frame.shape[1], frame.shape[0])
    )

    # Step 3: Process frames
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        overlay = frame.copy()

        # Draw the court plane as a semi-transparent gray polygon
        pts = np.array(court_quad, np.int32).reshape((-1,1,2))
        cv2.fillPoly(overlay, [pts], color=(100,100,100))
        alpha = 0.4
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        cv2.imshow("Court Overlay", frame)
        out_video.write(frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    out_video.release()
    cv2.destroyAllWindows()
    print("Saved video with court overlay as 'court_overlay.mp4'")

if __name__ == "__main__":
    main()
