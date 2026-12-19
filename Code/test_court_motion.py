import unittest
import cv2
import numpy as np

from court_motion import CourtMotion, _warp


class TestMotion(unittest.TestCase):
    def setUp(self):
        self.frame = np.random.default_rng(20).integers(0, 256, (540, 960), dtype=np.uint8)
        self.matrix = np.array([[3.0, 0, -200], [0, 2, -100], [0, 0, 1]])
        self.reference = CourtMotion(self.frame, self.matrix)

    def test_known_shift(self):
        transform = np.array([[1., 0., 21.], [0., 1., -13.], [0., 0., 1.]])
        moved = cv2.warpPerspective(self.frame, transform, (960, 540))
        registration = self.reference.compare(moved)
        self.assertEqual(registration.status, "adjusted")
        points = np.float32([[120, 200], [670, 290], [300, 390]])
        np.testing.assert_allclose(_warp(_warp(points, transform), registration.matrix),
                                   _warp(points, self.matrix), atol=1)

    def test_no_adjustment(self):
        for frame, expected in [(self.frame, "stable"), (self.frame[:100], "size_changed"),
                                (np.zeros_like(self.frame), "unverified")]:
            result = self.reference.compare(frame)
            self.assertEqual(result.status, expected)
            np.testing.assert_equal(result.matrix, self.matrix)

    def test_large_shift_and_local_motion(self):
        xy = np.random.default_rng(3).uniform([0, 0], [960, 540], (100, 2)).astype(np.float32)
        self.assertEqual(self.reference.fit(xy, xy+200).status, "remark")
        self.assertEqual(self.reference.fit(xy/10, xy/10+12).status, "unverified")


if __name__ == "__main__":
    unittest.main()
