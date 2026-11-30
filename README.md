# CSC 126 Midterm Project: Motion Detection and Object Tracking

A beginner-friendly program that watches a recorded video, finds moving objects,
draws a box and an ID number around each one, and shows a live status
(`MOTION DETECTED` / `No Motion`). It uses **classical OpenCV only** (no deep learning).

## Project structure
```
CSC126/
├── main.py                    the program (heavily commented)
├── samples_data_vtest.avi     sample video (pedestrians, 795 frames, 10 FPS)
├── requirements.txt           Python packages needed
├── README.md                  this file
├── screenshots/               real output images (monitoring view + motion mask)
├── documentation/
│   ├── PROJECT_REPORT.md      how it works, test results, limitations
│   └── demo_result.mp4        annotated output of the first 300 frames
└── tests/test_main.py         automatic tests (12)
```

## How to run
1. Install Python 3.9+ and the packages:
   ```
   pip install -r requirements.txt
   ```
2. Open a terminal **in this folder** (or any folder, the sample video is found automatically) and run:
   ```
   python main.py
   python main.py samples_data_vtest.avi          # explicit video
   python main.py myvideo.mp4 --method diff       # frame differencing instead of MOG2
   ```
3. Two windows open: **Monitoring View** (boxes, IDs, trails, status) and
   **Motion Mask** (white = what the computer thinks is moving).

### Controls (click the video window first)
| Key | Action |
|-----|--------|
| SPACE | pause / resume |
| N | step one frame (while paused) |
| + / - | faster / slower |
| S | save a screenshot |
| Q or ESC | quit (closing the window with X also works) |

### Options
| Option | Meaning |
|--------|---------|
| `--method mog2` (default) / `diff` | background model, or compare with previous frame |
| `--no-display` | no windows (servers, testing) |
| `--save-output out.mp4` | save the annotated video |
| `--max-frames N` | stop after N frames |

### Run the tests
```
python -m unittest discover -s tests -v
```

## Course topics covered
| Topic | Where in `main.py` |
|-------|--------------------|
| Image Operations (resize, grayscale, Gaussian blur) | `preprocess()` |
| Image Segmentation (absdiff / MOG2, threshold, morphology, contours) | `FrameDifferenceDetector`, `BackgroundSubtractionDetector`, `mask_to_boxes()` |
| Motion and Object Tracking (bounding boxes, IDs, trails) | `merge_boxes()`, `CentroidTracker` |

## How it works (short version)
1. **Resize + grayscale + blur** each frame so noise is ignored.
2. **Find moving pixels** (white in the mask).
3. **Dilate, find contours, drop small blobs, merge nearby boxes** → one box per object.
4. **Track:** each box is matched to the nearest object from the previous frame, keeping its ID.
5. **Status smoothing:** motion must last 3 frames to switch ON and be absent 8 frames to switch OFF, so the text does not flicker.

See `documentation/PROJECT_REPORT.md` for test results and limitations.
