"""The phone's place is found even when the marked picture shows no lines. The court is drawn through a known camera."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pandas as pd

import camera_steady
import court_camera
import point_finder

SIZE, FPS = (1920, 1080), 10
STILL = np.eye(3)
NOBODY = pd.DataFrame(columns=["frame", "x1", "y1", "x2", "y2"], dtype=float)


def phone(height=280.0):
    """A camera behind the middle of the near baseline, looking slightly down."""
    down = np.radians(9)
    R = np.array([[0, 1, 0], [-np.sin(down), 0, np.cos(down)], [np.cos(down), 0, np.sin(down)]])
    return court_camera.Camera(1000.0, cv2.Rodrigues(R)[0].ravel(), -R @ np.array([-640.0, 411.5, -height]), 0, 0, SIZE)


def court_picture(camera):
    picture = np.full((SIZE[1], SIZE[0], 3), (110, 80, 60), np.uint8)
    for _, line in court_camera._curves():
        cv2.polylines(picture, [np.round(camera.project(line)[0]).astype(int)], False, (240, 240, 240), 5)
    return picture


class FindCamera(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.camera = phone()
        ground = np.array([[0, 0, 0], [0, 823, 0], [2377, 823, 0], [2377, 0, 0]], float)
        cls.court = cv2.getPerspectiveTransform(cls.camera.project(ground)[0].astype(np.float32), ground[:, :2].astype(np.float32))
        court, dark = court_picture(cls.camera), np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
        cls.late, cls.never = (cls.film(name, pictures) for name, pictures in
                               (("late", [dark] * 10 + [court] * 40), ("never", [dark] * 50)))

    @classmethod
    def film(cls, name, pictures):
        path = str(Path(cls.dir.name) / f"{name}.mp4")
        out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
        for picture in pictures:
            out.write(picture)
        out.release()
        return path

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_a_marked_picture_without_lines(self):
        found = point_finder.find_camera(self.late, self.court, NOBODY, FPS, (np.arange(6.0), [STILL] * 6))
        self.assertGreater(found.coverage, point_finder.SURE_COVERAGE)
        self.assertAlmostEqual(found.pos[2], self.camera.pos[2], delta=5)

    def test_a_phone_that_was_turned_since(self):
        """The other moment's picture is first moved to where the marked one was; without knowing the move it doesn't count."""
        shift = np.float32([[1, 0, 90], [0, 1, 30], [0, 0, 1]])                       # pixels of a look (960 wide)
        turned = self.film("turned", [np.zeros((SIZE[1], SIZE[0], 3), np.uint8)] * 10 +
                           [cv2.warpPerspective(court_picture(self.camera), np.linalg.inv(shift @ np.diag([.5, .5, 1])) @ np.diag([.5, .5, 1]), SIZE)] * 40)
        corner = [[0, 0, 0]]
        found = point_finder.find_camera(turned, self.court, NOBODY, FPS, (np.arange(6.0), [shift] * 6))
        np.testing.assert_allclose(found.project(corner)[0] * SIZE[0] / found.size[0], self.camera.project(corner)[0], atol=3)
        for path in (None, (np.arange(6.0), [STILL] + [None] * 5)):
            self.assertLess(point_finder.find_camera(turned, self.court, NOBODY, FPS, path).coverage, point_finder.MIN_COVERAGE)

    def test_no_lines_at_all(self):
        found = point_finder.find_camera(self.never, self.court, NOBODY, FPS, (np.arange(6.0), [STILL] * 6))
        self.assertLess(found.coverage, point_finder.MIN_COVERAGE)

    def test_a_clear_marked_picture_needs_nothing_else(self):
        with mock.patch.object(camera_steady, "probe", side_effect=ValueError):
            found = point_finder.find_camera(self.late, self.court, NOBODY, FPS, (np.arange(6.0), [STILL] * 6), 2.0)
        self.assertGreater(found.coverage, point_finder.SURE_COVERAGE)

    def test_no_picture_at_all(self):
        self.assertIsNone(point_finder.find_camera(str(Path(self.dir.name) / "missing.mp4"), self.court, NOBODY, FPS))

    def test_the_way_back_to_the_marked_view(self):
        shift = np.float32([[1, 0, 25], [0, 1, 10], [0, 0, 1]])
        moved = camera_steady.to_marked_view(1.0, np.array([0.0, 5.0]), [shift, shift], *SIZE)
        np.testing.assert_allclose(cv2.perspectiveTransform(np.float32([[[100, 700]]]), moved)[0, 0], [150, 720], atol=0.1)
        self.assertIsNone(camera_steady.to_marked_view(1.0, np.arange(3.0), [shift, None, shift], *SIZE))


if __name__ == "__main__":
    unittest.main()
