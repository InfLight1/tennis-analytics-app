"""Offline regression tests. No weights, footage, GPU or cloud needed."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import app_view_eval as av


class Frames:
    def __init__(self, n):
        self.frames = iter(range(n))

    def read(self):
        i = next(self.frames, None)
        if i is None:
            return False, None
        return True, np.full((2, 2, 3), i, np.uint8)


class AppView(unittest.TestCase):
    def test_steps_and_centers(self):
        for fps, step in ((30, 1), (59.94, 2), (60, 2)):
            video = Frames(18)
            for start in (0, 9):
                mid = start + 4
                win = dict(n=9, start=start, frame=mid)
                out = dict(av.window_inputs(video, win, fps, True))
                self.assertEqual(out[mid][0, 0].tolist(), [mid-step, mid, mid+step])
                self.assertEqual(out[mid-1][0, 0].tolist(), [mid-2*step, mid-step, mid])
                self.assertEqual(out[min(out)][0, 0, 0], start)
                self.assertEqual(out[max(out)][0, 0, 2], start+8)
                self.assertEqual(len(out), 1 + 8//step)

    def test_odd_label_kept_and_truncated_video_rejected(self):
        win = dict(n=8, start=0, frame=3)
        out = dict(av.window_inputs(Frames(8), win, 60, False))
        self.assertEqual(out[3][0, 0, 0], 3)
        with self.assertRaises(ValueError):
            list(av.window_inputs(Frames(7), win, 60, False))

    def test_cache_rejects_legacy_or_changed_inputs(self):
        with tempfile.TemporaryDirectory() as d, patch.object(av, "CACHE", d):
            path, manifest = av._paths("abc", "vid")
            path.parent.mkdir()
            path.write_text("frame\n1\n")
            with self.assertRaises(ValueError):
                av.cached("abc", "vid", {})
            manifest.write_text(av.json.dumps(dict(version=av.CACHE_VERSION, windows={})))
            self.assertEqual(len(av.cached("abc", "vid", {})), 1)
            with self.assertRaises(ValueError):
                av.cached("abc", "vid", {"fps": 60})
            video = Path(d, "windows", "vid.mp4")
            video.parent.mkdir()
            video.touch()
            with self.assertRaisesRegex(ValueError, "cache inputs differ"):
                av.detect(video, "abc", "vid", {}, motion=True)


if __name__ == "__main__":
    unittest.main()
