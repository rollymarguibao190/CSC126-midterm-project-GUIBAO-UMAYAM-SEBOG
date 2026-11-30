"""
CSC 126 Midterm Project - Motion Detection and Object Tracking System

What this program does, in plain words:
    1. Opens a recorded video file.
    2. Finds the pixels that MOVE (frame differencing or background subtraction).
    3. Cleans the result and groups the pixels into moving objects (boxes).
    4. Gives every object an ID number and follows it from frame to frame.
    5. Shows a status ("MOTION DETECTED" / "No Motion") and the object count.

Topics used (from the project requirements):
    - Image Operations    : resize, grayscale, Gaussian blur
    - Image Segmentation  : absdiff / MOG2 + threshold + morphology + contours
    - Motion and Tracking : motion detection, bounding boxes, centroid tracking

Only classical OpenCV is used (no deep learning).

Run:
    python main.py                          (plays the bundled sample video)
    python main.py path/to/video.mp4
    python main.py video.mp4 --method diff  (use plain frame differencing)
    python main.py video.mp4 --no-display --save-output documentation/result.mp4

Controls (video window must be focused):
    SPACE  pause / resume          N  next frame (while paused)
    + / -  faster / slower         S  save a screenshot
    Q / ESC  quit  (or close the window with the X button)
"""

import argparse
import math
import os
import sys

import cv2
import numpy as np

# ---------------------------------------------------------------------
# SETTINGS (tweak these while testing; each one has a clear meaning)
# ---------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_VIDEO = os.path.join(HERE, "samples_data_vtest.avi")  # works from any folder

FRAME_WIDTH = 640         # every frame is resized to this width
BLUR_SIZE = (5, 5)        # blur strength (must be ODD numbers)
THRESHOLD_VALUE = 25      # (diff method) how different a pixel must be (0-255)
MIN_AREA = 400            # ignore moving blobs smaller than this (pixels)
DILATE_ITERATIONS = 2     # how much to "fatten" the white blobs
MERGE_GAP = 12            # boxes closer than this (pixels) become one box

MOG2_HISTORY = 150        # (mog2 method) frames the background model remembers
MOG2_VAR_THRESHOLD = 40   # (mog2 method) higher = less sensitive
WARMUP_FRAMES = 15        # (mog2 method) frames used to learn the background

MAX_MATCH_DISTANCE = 90   # tracker: max pixels an object may move per frame
MAX_MISSING_FRAMES = 25    # tracker: forget an object unseen this many frames
TRAIL_LENGTH = 25    
MIN_HITS_TO_COUNT = 3     # tracker: how many past positions to draw

ON_FRAMES = 3             # status turns ON  after this many motion frames in a row
OFF_FRAMES = 8            # status turns OFF after this many still frames in a row

WINDOW_MAIN = "Monitoring View"
WINDOW_MASK = "Motion Mask (what the computer sees)"


# ---------------------------------------------------------------------
# Video input
# ---------------------------------------------------------------------
def open_video(path):
    """Open the video file, or raise a clear error if it cannot be opened."""
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise IOError(
            f"Could not open video: '{path}'. "
            "Check the file name, the folder, and that the file is a valid video."
        )
    return capture


def safe_fps(capture):
    """Return a usable FPS. Handles 0, negative, NaN, infinity and absurd values."""
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0 or fps > 240:
        return 30.0
    return fps


def frame_delay_ms(fps, speed=1.0):
    """Milliseconds to wait between frames. Never returns 0 (0 = wait forever!)."""
    return max(1, int(1000 / (fps * speed)))


# ---------------------------------------------------------------------
# IMAGE OPERATIONS
# ---------------------------------------------------------------------
def preprocess(frame):
    """
    Resize -> grayscale -> blur.
    Returns the resized color frame (for drawing) and the blurred gray frame
    (for comparing).
    """
    height, width = frame.shape[:2]
    new_height = max(1, int(height * FRAME_WIDTH / width))  # keep aspect ratio
    frame = cv2.resize(frame, (FRAME_WIDTH, new_height))

    # Grayscale: we only need brightness to detect change, not color.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Blur: smooths out tiny camera noise so it is not mistaken for motion.
    blurred = cv2.GaussianBlur(gray, BLUR_SIZE, 0)
    return frame, blurred


# ---------------------------------------------------------------------
# IMAGE SEGMENTATION + MOTION DETECTION
# ---------------------------------------------------------------------
def merge_boxes(boxes, gap=0):
    """
    Merge only OVERLAPPING boxes (IoU-based), not merely nearby ones.
    This preserves separate people walking close together.
    """
    if len(boxes) <= 1:
        return boxes
    rects = [list(b) for b in boxes]  # [x,y,w,h]
    merged = True
    while merged:
        merged = False
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                if _iou(rects[i], rects[j]) > 0.15:  # significant overlap only
                    a, b = rects[i], rects[j]
                    x1, y1 = min(a[0], b[0]), min(a[1], b[1])
                    x2 = max(a[0] + a[2], b[0] + b[2])
                    y2 = max(a[1] + a[3], b[1] + b[3])
                    rects[i] = [x1, y1, x2 - x1, y2 - y1]
                    del rects[j]
                    merged = True
                    break
            if merged:
                break
    return [tuple(r) for r in rects]

def _iou(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    return inter / float(aw * ah + bw * bh - inter)


def mask_to_boxes(mask):
    # Minimal dilation (1 iter) — just enough to connect body parts
    mask = cv2.dilate(mask, None, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_AREA:
            continue
        x, y, w, h = cv2.boundingRect(c)
        aspect = h / float(w) if w > 0 else 0
        # Reject wide/short blobs (shadows, lighting changes on ground)
        if not (1.2 <= aspect <= 6.0):
            continue
        # Reject blobs touching the very top/bottom edge (often artifacts)
        if h < FRAME_WIDTH * 0.03:
            continue
        boxes.append((x, y, w, h))
    return mask, merge_boxes(boxes)


class FrameDifferenceDetector:
    """Compares each frame with the PREVIOUS one. Simple, fast, but edge-only."""
    name = "diff"
    warmup = 1  # needs one earlier frame

    def __init__(self):
        self.previous = None

    def detect(self, gray):
        if self.previous is None:
            self.previous = gray
            return np.zeros_like(gray), []
        difference = cv2.absdiff(self.previous, gray)          # how much changed?
        self.previous = gray
        _, mask = cv2.threshold(difference, THRESHOLD_VALUE, 255, cv2.THRESH_BINARY)
        return mask_to_boxes(mask)


class BackgroundSubtractionDetector:
    """
    Learns what the still background looks like (MOG2) and marks everything
    that differs from it. Gives whole-body blobs instead of edges, and keeps
    detecting an object that pauses for a moment.
    """
    name = "mog2"
    warmup = WARMUP_FRAMES

    def __init__(self):
        self.model = cv2.createBackgroundSubtractorMOG2(
            history=MOG2_HISTORY, varThreshold=MOG2_VAR_THRESHOLD, detectShadows=True)
        self.seen = 0

    def detect(self, gray):
        mask = self.model.apply(gray)
        self.seen += 1
        # Shadows are marked 127; keep only definite foreground (255).
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        # Open removes tiny specks of noise.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if self.seen <= self.warmup:      # background still being learned
            return np.zeros_like(mask), []
        return mask_to_boxes(mask)


# ---------------------------------------------------------------------
# OBJECT TRACKING (centroid tracker)
# ---------------------------------------------------------------------
class CentroidTracker:
    """
    Gives each moving object an ID and follows it across frames.
    Idea: every frame, match each new box to the nearest known object.
    Unmatched boxes become NEW objects; objects unseen for a while are dropped.
    """

    def __init__(self):
        self.next_id = 1
        self.objects = {}   # id -> {"box":..., "centroid":..., "missing":int, "trail":[...]}

    @staticmethod
    def _centroid(box):
        x, y, w, h = box
        return (x + w / 2.0, y + h / 2.0)

    def update(self, boxes):
        centroids = [self._centroid(b) for b in boxes]

        # All (distance, object id, box index) pairs, closest first (greedy match).
        pairs = []
        for oid, obj in self.objects.items():
            for i, c in enumerate(centroids):
                d = math.hypot(obj["centroid"][0] - c[0], obj["centroid"][1] - c[1])
                if d <= MAX_MATCH_DISTANCE:
                    pairs.append((d, oid, i))
        pairs.sort()

        used_objects, used_boxes = set(), set()
        for d, oid, i in pairs:
            if oid in used_objects or i in used_boxes:
                continue
            obj = self.objects[oid]
            obj.update(box=boxes[i], centroid=centroids[i], missing=0,
                       hits=obj.get("hits", 1) + 1)          # <-- MODIFIED            obj["trail"].append(centroids[i])
            obj["trail"] = obj["trail"][-TRAIL_LENGTH:]
            used_objects.add(oid)
            used_boxes.add(i)

        # Objects not matched this frame: count how long they have been missing.
        for oid in list(self.objects):
            if oid not in used_objects:
                self.objects[oid]["missing"] += 1
                if self.objects[oid]["missing"] > MAX_MISSING_FRAMES:
                    del self.objects[oid]

        # Boxes not matched to anything: brand-new objects.
        for i, box in enumerate(boxes):
            if i not in used_boxes:
                self.objects[self.next_id] = {
                    "box": box, "centroid": centroids[i],
                    "missing": 0, "hits": 1, "trail": [centroids[i]]}
                self.next_id += 1

        # Only report objects visible right now.
        return {oid: o for oid, o in self.objects.items() if o["missing"] == 0}

            # Only report objects visible right now.
        return {oid: o for oid, o in self.objects.items() if o["missing"] == 0}


def confirmed_tracks(tracked):                          # <-- ADD THESE 3 LINES
    """Keep only objects seen MIN_HITS_TO_COUNT times (rejects 1-frame noise)."""
    return {oid: o for oid, o in tracked.items()
            if o.get("hits", 1) >= MIN_HITS_TO_COUNT}


class StatusSmoother:
    """
    Stops the status text from flickering: motion must be seen ON_FRAMES times
    in a row to switch ON, and be absent OFF_FRAMES times in a row to switch OFF.
    """

    def __init__(self):
        self.active = False
        self.streak = 0

    def update(self, motion_now):
        if motion_now != self.active:
            self.streak += 1
            limit = ON_FRAMES if motion_now else OFF_FRAMES
            if self.streak >= limit:
                self.active = motion_now
                self.streak = 0
        else:
            self.streak = 0
        return self.active


# ---------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------
def put_text(frame, text, pos, scale, color, thickness=2):
    """Text with a dark outline so it stays readable on any background."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, text, pos, font, scale, (0, 0, 0), thickness + 3)
    cv2.putText(frame, text, pos, font, scale, color, thickness)


def draw_results(frame, tracked, active, frame_no=None):
    """Draw boxes, IDs, trails, the status text and the object count."""
    for oid, obj in tracked.items():
        x, y, w, h = obj["box"]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        put_text(frame, f"ID {oid}", (x, max(15, y - 6)), 0.5, (0, 255, 255))
        trail = np.array(obj["trail"], dtype=np.int32).reshape(-1, 1, 2)
        if len(trail) > 1:
            cv2.polylines(frame, [trail], False, (255, 128, 0), 2)

    if active:
        status, color = "MOTION DETECTED", (0, 0, 255)   # red (BGR order!)
    else:
        status, color = "No Motion", (0, 200, 0)          # green

    put_text(frame, f"Status: {status}", (10, 25), 0.7, color)
    put_text(frame, f"Objects: {len(tracked)}", (10, 52), 0.6, (255, 255, 255))
    if frame_no is not None:
        put_text(frame, f"Frame: {frame_no}", (10, 78), 0.5, (255, 255, 255), 1)
    return frame


# ---------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="CSC 126 motion detection and tracking")
    p.add_argument("video", nargs="?", default=DEFAULT_VIDEO, help="path to a video file")
    p.add_argument("--method", choices=["mog2", "diff"], default="mog2",
                   help="motion method: mog2 (background model, default) or diff (frame differencing)")
    p.add_argument("--no-display", action="store_true",
                   help="do not open windows (for servers / automatic testing)")
    p.add_argument("--save-output", metavar="FILE",
                   help="write the annotated video to FILE (e.g. result.mp4)")
    p.add_argument("--save-frames", metavar="DIR",
                   help="save the annotated frames listed in --frames into DIR")
    p.add_argument("--frames", type=int, nargs="*", default=[],
                   help="frame numbers to save with --save-frames")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = all)")
    return p.parse_args(argv)


def run(args):
    """Process the video. Returns (exit_code, stats_dict)."""
    try:
        capture = open_video(args.video)
    except IOError as error:
        print(f"[ERROR] {error}")
        return 1, {}

    writer = None
    show = not args.no_display
    stats = {"frames": 0, "motion_frames": 0, "max_objects": 0, "ids": 0}

    try:
        fps = safe_fps(capture)
        speed = 1.0
        detector = (BackgroundSubtractionDetector() if args.method == "mog2"
                    else FrameDifferenceDetector())
        tracker = CentroidTracker()
        smoother = StatusSmoother()
        paused, step_once = False, False
        output, mask = None, None
        frames_read = 0

        if show:
            print("Playing... SPACE=pause  N=step  +/-=speed  S=screenshot  Q/ESC=quit")
        if args.save_frames:
            os.makedirs(args.save_frames, exist_ok=True)

        while True:
            if not paused or step_once:
                step_once = False
                success, frame = capture.read()
                if not success:
                    if frames_read == 0:
                        print("[ERROR] The video opened but no frames could be read.")
                        return 1, stats
                    print("End of video.")
                    break
                frames_read += 1
                if args.max_frames and frames_read > args.max_frames:
                    print(f"Stopped after {args.max_frames} frames.")
                    break

                frame, gray = preprocess(frame)
                mask, boxes = detector.detect(gray)
                tracked = tracker.update(boxes)
                confirmed = confirmed_tracks(tracked)              # <-- ADDED
                active = smoother.update(len(confirmed) > 0)       # <-- CHANGED
                output = draw_results(frame, confirmed, active, frames_read)  # <-- CHANGED

                stats["frames"] = frames_read
                stats["motion_frames"] += int(active)
                stats["max_objects"] = max(stats["max_objects"], len(confirmed))
                stats["ids"] = tracker.next_id - 1

                if args.save_output:
                    if writer is None:
                        h, w = output.shape[:2]
                        writer = cv2.VideoWriter(args.save_output,
                                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                        if not writer.isOpened():
                            print(f"[WARNING] Cannot write '{args.save_output}'. Continuing without saving.")
                            writer, args.save_output = None, None
                    if writer is not None:
                        writer.write(output)
                if args.save_frames and frames_read in args.frames:
                    cv2.imwrite(os.path.join(args.save_frames, f"frame_{frames_read:04d}.png"), output)
                    cv2.imwrite(os.path.join(args.save_frames, f"mask_{frames_read:04d}.png"), mask)

                if show:
                    cv2.imshow(WINDOW_MAIN, output)
                    cv2.imshow(WINDOW_MASK, mask)

            if not show:
                continue

            # waitKey both delays playback AND listens for key presses.
            key = cv2.waitKey(frame_delay_ms(fps, speed)) & 0xFF
            key = ord(chr(key).lower()) if 65 <= key <= 90 else key   # Caps Lock safe
            if key in (ord("q"), 27):                  # 27 = ESC key
                break
            if key == ord(" "):
                paused = not paused
            elif key == ord("n"):
                paused, step_once = True, True
            elif key in (ord("+"), ord("=")):
                speed = min(8.0, speed * 1.5)
            elif key in (ord("-"), ord("_")):
                speed = max(0.125, speed / 1.5)
            elif key == ord("s") and output is not None:
                name = f"screenshot_{frames_read:04d}.png"
                cv2.imwrite(name, output)
                print(f"Saved {name}")
            # Window closed with the X button?
            if cv2.getWindowProperty(WINDOW_MAIN, cv2.WND_PROP_VISIBLE) < 1:
                break
        return 0, stats

    except KeyboardInterrupt:
        print("Interrupted.")
        return 0, stats
    except cv2.error as error:
        print(f"[ERROR] OpenCV failed: {error}")
        if show:
            print("Tip: if no window can open on this computer, add --no-display.")
        return 1, stats
    finally:
        # Always runs, even after an error: free the video and the windows.
        capture.release()
        if writer is not None:
            writer.release()
        if show:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass


def main(argv=None):
    args = parse_args(argv)
    code, stats = run(args)
    if stats.get("frames"):
        print(f"Summary: {stats['frames']} frames, status ON in {stats['motion_frames']}, "
              f"max {stats['max_objects']} objects at once, {stats['ids']} IDs assigned.")
    return code


if __name__ == "__main__":
    sys.exit(main())
