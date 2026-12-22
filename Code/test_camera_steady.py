import unittest

import cv2
import numpy as np
import pandas as pd

import camera_steady as cs


def background():
    rng = np.random.default_rng(4)
    img = cv2.resize(rng.integers(0, 256, (90, 160), dtype=np.uint8), (cs.W * 2, cs.H * 2), interpolation=cv2.INTER_CUBIC)
    return img


def view(img, dx, dy, turn=0.0):
    """What the phone sees after moving by (dx, dy) pixels and turning a little; also frame -> marked view."""
    M = np.vstack([cv2.getRotationMatrix2D((cs.W / 2, cs.H / 2), turn, 1.0), [0, 0, 1]])
    M = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]]) @ M
    big = np.array([[1, 0, -cs.W / 2], [0, 1, -cs.H / 2], [0, 0, 1.0]])
    return cv2.warpPerspective(img, M @ big, (cs.W, cs.H)), np.linalg.inv(M)


class TestCameraSteady(unittest.TestCase):
    def setUp(self):
        self.img = background()
        self.marked, _ = view(self.img, 0, 0)

    def check(self, moves):
        track = cs.CameraTrack(self.marked)
        for dx, dy, turn in moves:
            frame, truth = view(self.img, dx, dy, turn)
            track.add(frame)
            self.assertIsNotNone(track.poses[-1])
            np.testing.assert_allclose(cs._move(track.poses[-1], cs.PROBE), cs._move(truth, cs.PROBE), atol=1.0)

    def test_still(self):
        self.check([(0, 0, 0)] * 3)

    def test_sway(self):
        self.check([(25 * np.sin(i / 2), 6 * np.cos(i / 3), np.sin(i / 4)) for i in range(20)])

    def test_bump(self):
        self.check([(0, 0, 0), (0, 0, 0), (90, -40, 2), (90, -40, 2)])

    def test_moving_player_is_ignored(self):
        track = cs.CameraTrack(self.marked)
        frame, truth = view(self.img, 12, -5)
        frame = frame.copy()
        frame[100:330, 400:560] = 30
        track.add(frame)
        np.testing.assert_allclose(cs._move(track.poses[-1], cs.PROBE), cs._move(truth, cs.PROBE), atol=1.0)

    def test_lost_view(self):
        track = cs.CameraTrack(self.marked)
        track.add(np.zeros((cs.H, cs.W), np.uint8))
        self.assertIsNone(track.poses[0])

    def test_detections_move_and_come_back(self):
        _, a = view(self.img, 0, 0)
        _, b = view(self.img, 40, -10)
        times, poses = np.array([0.0, 1.0]), [a, b]
        df = pd.DataFrame({"frame": [0, 30, 30], "pixel_x": [800.0, 2000.0, np.nan], "pixel_y": [900.0, 1000.0, np.nan],
                           "x1": 10.0, "y1": 800.0, "x2": 50.0, "y2": 850.0})
        out = cs.steady(df, times, poses, 30, cs.W * 4, cs.H * 4)
        self.assertAlmostEqual(out.pixel_x[0], 800, places=1)
        self.assertAlmostEqual(out.pixel_x[1], 2000 - 160, delta=1)
        self.assertAlmostEqual(out.pixel_y[1], 1000 + 40, delta=1)
        self.assertTrue(np.isnan(out.pixel_x[2]))
        back = cs.steady(out, times, poses, 30, cs.W * 4, cs.H * 4, undo=True)
        np.testing.assert_allclose(back.to_numpy(float), df.to_numpy(float), atol=0.01)

    def test_other_picture_shapes(self):
        _, b = view(self.img, 0, -10)
        df = pd.DataFrame({"frame": [0], "pixel_x": [500.0], "pixel_y": [900.0], "x1": 1.0, "y1": 1.0, "x2": 2.0, "y2": 2.0})
        out = cs.steady(df, np.array([0.0]), [b], 30, cs.W, cs.H * 3)          # tall: 3 video pixels per look pixel
        self.assertAlmostEqual(out.pixel_y[0], 900 + 30, delta=1)

    def test_never_seen_leaves_pixels_alone(self):
        df = pd.DataFrame({"frame": [0], "pixel_x": [1.0], "pixel_y": [2.0], "x1": 0.0, "y1": 0.0, "x2": 1.0, "y2": 1.0})
        pd.testing.assert_frame_equal(cs.steady(df, np.array([0.0]), [None], 30, 1920, 1080), df)


if __name__ == "__main__":
    unittest.main()
