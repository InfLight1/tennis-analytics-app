"""Real cuts against players who only seem to jump. Run: python test_video_cuts.py"""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

import video_cuts

CUT = 60


def film(path, cut):
    """120 frames of a still court with camera noise and key frames; somebody walks through the picture. With `cut`, the light and
    the trees are different from frame CUT on."""
    rng = np.random.default_rng(0)
    trees = [cv2.resize(rng.integers(60, 180, (45, 80), np.uint8), (640, 360), interpolation=cv2.INTER_LINEAR) for _ in range(2)]
    trees[1] = np.uint8(0.8 * trees[0] + 0.2 * trees[1])
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
    for k in range(120):
        picture = trees[int(cut and k >= CUT)].astype(int) + rng.integers(-2, 3, (360, 640))
        picture[200:300, max(4 * k - 80, 0):max(4 * k - 40, 0)] = 30
        out.write(cv2.cvtColor(np.uint8(np.clip(picture, 0, 255)), cv2.COLOR_GRAY2BGR))
    out.release()


class VideoCuts(unittest.TestCase):
    def test_only_a_change_of_the_whole_picture_is_a_cut(self):
        with tempfile.TemporaryDirectory() as folder:
            for cut in (True, False):
                video = Path(folder) / f"{cut}.mp4"
                film(video, cut)
                self.assertEqual(video_cuts.real_cuts(video, [2, 30, CUT, 84, 119], workers=2), [CUT] if cut else [])

    def test_no_video_no_cuts(self):
        self.assertEqual(video_cuts.real_cuts("nowhere.mp4", [50]), [])


if __name__ == "__main__":
    unittest.main()
