"""The court finder on drawn courts: the right court to the pixel, also where a flat court would fit another way."""
import unittest

import cv2
import numpy as np

import court_camera
import court_detect
import court_finder
import point_finder
from test_find_camera import NOBODY, SIZE, court_picture, phone


class CourtFinder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.camera = phone(320)
        cls.picture = court_picture(cls.camera)
        cls.true = cls.camera.project(court_finder.GROUND)[0]

    def test_the_court_to_the_pixel(self):
        found = court_finder.find_court(self.picture)
        self.assertTrue(found["ok"])
        np.testing.assert_allclose(list(found["points"].values()), self.true, atol=2)

    def test_no_court(self):
        for picture in (np.zeros_like(self.picture), np.full_like(self.picture, 120)):
            self.assertFalse(court_finder.find_court(picture)["ok"])
            self.assertIsNone(court_finder.find_camera(cv2.resize(picture, (3840, 2160))))

    def test_lines_that_go_on_behind_the_baseline(self):
        """The service line taken for the baseline: the sidelines go on towards the camera."""
        found = court_camera.stripes(cv2.resize(self.picture, (3840, 2160)))
        def cam(first):
            ground = np.float32([(first, 0), (first, 823), (2377, 823), (2377, 0)])
            pixels = self.camera.project(np.c_[ground, np.zeros(4)])[0].astype(np.float32)
            return court_camera.from_homography(cv2.getPerspectiveTransform(court_detect.CORNERS, pixels), (3840, 2160))
        self.assertLess(court_camera.sidelines_go_on(cam(0), found), 0.1)
        self.assertGreater(court_camera.sidelines_go_on(cam(549), found), 0.8)

    def test_a_camera_nobody_could_have_put_there(self):
        self.assertTrue(court_camera.possible(self.camera))
        far = court_camera.Camera(60, self.camera.rvec, self.camera.tvec * 1000, 0, 0, SIZE)
        self.assertFalse(court_camera.possible(far))

    def test_a_badly_marked_court_is_repaired(self):
        """Two points swapped between the lines: the analysis finds the court itself instead."""
        ground = court_finder.GROUND[:4, :2].astype(np.float32)
        wrong = self.true[:4].astype(np.float32) + np.float32([(0, -190), (0, -190), (0, 0), (0, 0)])
        court = cv2.getPerspectiveTransform(wrong, ground)
        self.assertLess(point_finder.fit_camera(court, self.picture).coverage, point_finder.SURE_COVERAGE)
        import tempfile, pathlib
        with tempfile.TemporaryDirectory() as d:
            path = str(pathlib.Path(d) / "court.mp4")
            out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, SIZE)
            for _ in range(20):
                out.write(self.picture)
            out.release()
            found = point_finder.find_camera(path, court, NOBODY, 10)
        self.assertAlmostEqual(found.pos[2], 320, delta=5)


if __name__ == "__main__":
    unittest.main()
