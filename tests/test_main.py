"""Automatic tests. Run from the project folder:  python -m unittest discover -s tests -v"""
import math, os, sys, tempfile, unittest
import cv2, numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import main  # noqa: E402


class FakeCapture:
    def __init__(self, fps): self.fps = fps
    def get(self, prop): return self.fps


def make_video(path, frames, size=(320, 240), moving=True):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, size)
    for i in range(frames):
        img = np.full((size[1], size[0], 3), 90, np.uint8)
        if moving:
            cv2.rectangle(img, (10 + i * 8, 100), (60 + i * 8, 170), (255, 255, 255), -1)
        w.write(img)
    w.release()


class HelperTests(unittest.TestCase):
    def test_fps_edge_cases(self):
        for bad in (0, -5, float("nan"), float("inf"), 5000):
            self.assertEqual(main.safe_fps(FakeCapture(bad)), 30.0)
        self.assertEqual(main.safe_fps(FakeCapture(10)), 10)

    def test_delay_never_zero(self):          # waitKey(0) would hang forever
        self.assertGreaterEqual(main.frame_delay_ms(5000), 1)
        self.assertGreaterEqual(main.frame_delay_ms(240, 8.0), 1)

    def test_merge_boxes(self):
        merged = main.merge_boxes([(10, 10, 5, 50), (20, 10, 5, 50), (300, 300, 20, 20)])
        self.assertEqual(len(merged), 2)

    def test_status_hysteresis(self):
        s = main.StatusSmoother()
        self.assertFalse(s.update(True))      # one-frame blip is ignored
        self.assertFalse(s.update(False))
        for _ in range(main.ON_FRAMES): s.update(True)
        self.assertTrue(s.active)
        self.assertTrue(s.update(False))      # one still frame does not switch off

    def test_tracker_keeps_id_and_forgets(self):
        t = main.CentroidTracker()
        a = t.update([(100, 100, 20, 40)])
        b = t.update([(110, 100, 20, 40)])
        self.assertEqual(list(a), list(b))
        for _ in range(main.MAX_MISSING_FRAMES + 2): t.update([])
        self.assertEqual(t.objects, {})


class VideoTests(unittest.TestCase):
    def setUp(self): self.dir = tempfile.mkdtemp()

    def run_main(self, *argv): return main.main(list(argv) + ["--no-display"])

    def test_missing_file(self):
        self.assertEqual(main.main(["nope.mp4", "--no-display"]), 1)

    def test_corrupt_file(self):
        p = os.path.join(self.dir, "bad.mp4")
        with open(p, "wb") as f: f.write(b"not a video at all")
        self.assertEqual(self.run_main(p), 1)

    def test_one_frame_video_is_processed(self):
        p = os.path.join(self.dir, "one.avi"); make_video(p, 1)
        code, stats = main.run(main.parse_args([p, "--no-display"]))
        self.assertEqual((code, stats["frames"]), (0, 1))   # first frame IS processed now

    def test_moving_box_detected_both_methods(self):
        p = os.path.join(self.dir, "move.avi"); make_video(p, 30)
        for method in ("mog2", "diff"):
            code, stats = main.run(main.parse_args([p, "--no-display", "--method", method]))
            self.assertEqual(code, 0)
            self.assertGreaterEqual(stats["max_objects"], 1, method)

    def test_still_video_no_false_alarm(self):
        p = os.path.join(self.dir, "still.avi"); make_video(p, 30, moving=False)
        _, stats = main.run(main.parse_args([p, "--no-display"]))
        self.assertEqual(stats["motion_frames"], 0)

    def test_save_output(self):
        p = os.path.join(self.dir, "m.avi"); make_video(p, 10)
        out = os.path.join(self.dir, "out.mp4")
        self.assertEqual(self.run_main(p, "--save-output", out), 0)
        self.assertGreater(os.path.getsize(out), 0)

    def test_runs_from_other_folder(self):
        old = os.getcwd(); os.chdir(self.dir)
        try:
            self.assertEqual(self.run_main("--max-frames", "5"), 0)   # default video found
        finally:
            os.chdir(old)


if __name__ == "__main__":
    unittest.main()
