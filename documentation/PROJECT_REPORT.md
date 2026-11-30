# Project Report: Motion Detection and Object Tracking (CSC 126)

## 1. Pipeline
`video → resize/gray/blur → motion mask → boxes → tracker (IDs) → status → display`

| Stage | Technique | Function |
|-------|-----------|----------|
| Image Operations | resize, BGR→gray, Gaussian blur 5×5 | `preprocess` |
| Segmentation | MOG2 background model (default) or absdiff + threshold 25 | `*Detector.detect` |
| Cleanup | opening / dilation, minimum area 400 px, merge boxes within 12 px | `mask_to_boxes`, `merge_boxes` |
| Tracking | nearest-centroid matching (max 60 px jump, forget after 8 missed frames) | `CentroidTracker` |
| Status | hysteresis: ON after 3 motion frames, OFF after 8 still frames | `StatusSmoother` |

## 2. Test results (executed)
Environment: OpenCV 5.0.0, headless (`--no-display`) on `samples_data_vtest.avi`.

| Test | Result |
|------|--------|
| Full sample video, MOG2 | 795 frames processed, up to 8 objects at once, 54 IDs assigned |
| Full sample video, frame difference | 795 frames processed, up to 8 objects at once, 77 IDs assigned |
| Run from a different folder | works (default path is relative to `main.py`) |
| Missing file / corrupt file | clear message, exit code 1 |
| One-frame video | first frame is now processed (it was skipped before) |
| Still synthetic video | 0 false alarms |
| Moving synthetic rectangle | detected by both methods |
| 12 automatic unit tests (`tests/`) | all pass |

Screenshots in `screenshots/` come from these runs (frames 100, 300, 700).

**Not tested by the author's automated environment:** the interactive windows and keyboard keys
(SPACE, N, +/-, S, Q, ESC, closing with X) and real-time playback speed. The code for them is in place;
please try them once on your own computer and add your own screenshot.

## 3. Method comparison (frame 100 of the sample video)
| | MOG2 | Frame difference |
|--|------|------------------|
| Box shape | whole body | whole body after merging |
| Person standing still | gradually absorbed into the background, box lost | lost immediately (nothing changes) |
| Distant small person | missed in this frame | detected |
| Nearby people | merged into one box in some frames | merged more often |
| Warm-up | first 15 frames show nothing | 1 frame |

## 4. Limitations (be honest in your presentation)
1. **Merged people:** two people walking close together become one box and one ID (frames ~300, ~500).
2. **Still objects vanish:** anything that stops moving is not "motion". MOG2 absorbs it into the background after a while.
3. **ID switches:** nearest-centroid tracking can swap IDs when paths cross, and gives a new ID after an object is lost for more than 8 frames. 54 IDs for far fewer real people shows this.
4. **Fixed camera only:** camera movement makes the whole scene "move".
5. **Lighting changes / shadows:** sudden brightness changes can cause false boxes. MOG2 shadow marking reduces, but does not remove, this.
6. **Settings tuned on one video** (pedestrians, 640 px wide). Other scenes may need different `MIN_AREA`, `MOG2_VAR_THRESHOLD` or `MAX_MATCH_DISTANCE` (all at the top of `main.py`).
7. The tracker counts moving *blobs*, not verified people.

## 5. Changes made after the review
| Review item | Fix |
|-------------|-----|
| B1 relative default path | path built from `main.py` location |
| B2 "Objects" = blob count | boxes are merged, and the count is tracked objects |
| B3 no try/finally | `try/except/finally` always releases video, writer, windows; `cv2.error` handled |
| B4 FPS 0 / NaN / huge | `safe_fps` and `frame_delay_ms` (never 0) |
| B5 Caps Lock Q, X button | keys lower-cased; window visibility checked |
| B6 first frame skipped | every frame is processed and shown |
| L1 threshold cliff | MOG2 default (adaptive); diff mode kept as an option |
| L2 two edge boxes | `merge_boxes` |
| L3 flickering status | `StatusSmoother` |
| L4 synthetic-only tuning | tuned and tested on the real sample video |
| No object tracking | `CentroidTracker` with IDs and trails |
| README / screenshots / docs missing | all added; `#README` removed |
| Controls | added N (step), +/- (speed), S (screenshot) |
