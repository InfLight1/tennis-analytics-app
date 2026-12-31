"""The networks that watch the end of a point: what they get to see, and what the app does with their answer."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

import call_certainty
import point_finder
import point_watcher as pw
from test_ball_flight import FPS, court_matrix, phone, scene
from test_call_certainty import NEAR_THE_LINE, WELL_OUT, rally

LAST = 200                      # frames in the made-up video
TO_COURT = court_matrix(phone()) @ np.diag([2, 2, 1.0])          # of a picture 1920 wide


def film(folder, size, bright=lambda f: 90):
    path = str(Path(folder) / f"{size[0]}.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
    for f in range(LAST):
        picture = np.full((size[1], size[0], 3), bright(f), np.uint8)
        x = size[0] * f // 250                                     # something that moves
        picture[-size[1] // 5:, x:x + size[0] // 8] = 160
        cv2.circle(picture, (size[0] // 2, size[1] // 2), size[0] // 60, (0, 255, 255), -1)
        out.write(picture)
    out.release()
    return path


def reader(video, width, frames=range(LAST), **more):
    """The ball lies still in the middle of the picture and is seen in these frames."""
    balls = pd.DataFrame([dict(frame=f, pixel_x=width / 2, pixel_y=width * 9 / 32, confidence=0.9) for f in frames])
    path = np.tile([point_finder.WIDTH / 2, point_finder.WIDTH * 9 / 32, 1], (LAST, 1)).astype(float)
    s = 1920 / width
    return pw.Reader(video, balls, path, TO_COURT @ np.diag([s, s, 1]), FPS, True, **more)


class Reader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.hd, cls.small = film(cls.folder.name, (1920, 1080)), film(cls.folder.name, (1280, 720))

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_sees_the_same_in_a_smaller_video(self):
        a, b = reader(self.hd, 1920).read(100), reader(self.small, 1280).read(100)
        self.assertEqual(a["whole"].shape, (pw.STEPS, 288, 512, 3))
        self.assertLess(np.abs(a["whole"].astype(int) - b["whole"]).mean(), 3)
        for k in ("corner", "marks", "facts", "inside"):
            np.testing.assert_allclose(a[k], b[k], atol=0.01, err_msg=k)
        self.assertEqual(a["corner"][-1].tolist(), [960 - 112, 540 - 112])

    def test_ends_a_little_after_the_rally_and_not_after_the_video(self):
        got = reader(self.hd, 1920).read(100)
        self.assertEqual(got["frames"][-1] + pw.EVERY, 100 + int(round(pw.AFTER_S * FPS)) // 2 * 2)
        self.assertTrue(got["there"].all())
        late = reader(self.hd, 1920).read(LAST - 5)
        self.assertEqual(late["there"].tolist(), (late["frames"] < LAST).tolist())
        self.assertTrue((late["whole"][~late["there"]] == pw.GREY).all())

    def test_nothing_to_see_where_no_ball_is_about(self):
        self.assertIsNone(reader(self.hd, 1920, frames=[0, 1]).read(150))

    def test_stops_at_a_cut(self):
        with tempfile.TemporaryDirectory() as folder:
            r = reader(film(folder, (1920, 1080), lambda f: 40 if f < 130 else 200), 1920)
            before, after = r.read(100), r.read(140)
            self.assertEqual(before["frames"][before["there"]].max(), 128)
            self.assertEqual(after["frames"][after["there"]].min(), 130)

    def test_a_covered_board_is_grey_in_every_view(self):
        got = reader(self.hd, 1920, covered=[(0.4, 0.4, 0.6, 0.6)]).read(100)
        self.assertTrue((got["whole"][:, 130:160, 220:290] == pw.GREY).all())
        self.assertTrue((got["close"][:, :, 20:200, 20:200] == pw.GREY).all())


class Networks(unittest.TestCase):
    def test_the_weights_fit_and_a_rally_nobody_saw_stays_empty(self):
        with tempfile.TemporaryDirectory() as folder:
            r = reader(film(folder, (1920, 1080)), 1920, frames=range(110))
            events = pd.DataFrame(dict(rally_id=[3, 3, 7], frame=[60, 80, 199], event_type=["hit", "bounce", "hit"], player_side=["near", "", "far"]))
            r.sure_ball = r.sure_ball[r.sure_ball < 100]
            said = pw.watch(events, r)
        self.assertEqual(said.columns.tolist(), ["rally_id", *pw.TOLD])
        self.assertEqual(said.rally_id.tolist(), [3, 7])
        self.assertTrue(np.isfinite(said.loc[0, pw.TOLD].to_numpy(float)).all())
        self.assertTrue(said.loc[1, pw.TOLD].isna().all())

    def test_reads_the_winner_off_the_time_after_the_point(self):
        frames = 100 + 2 * np.arange(-40, 40)
        said, after = np.zeros((2, pw.STEPS, 7)), (frames - 100) / FPS
        said[0, (after > 0.3) & (after <= 2.6), pw.NEAR_WON] = 2
        said[1, :, pw.NEAR_WON] = -1
        said[:, (after > 0.3) & (after <= 1.6), pw.PLAY] = -3
        said[:, 50, pw.FAR_HIT] = 4
        rally_seen = dict(frames=frames, there=np.ones(pw.STEPS, bool))
        self.assertEqual(pw.read_off(said, rally_seen, 100, True, FPS), [2, -1, -3, 4])
        self.assertEqual(pw.read_off(said, rally_seen, 100, False, FPS)[3], 0)

    def test_dots_are_where_the_ball_is(self):
        marks = torch.full((1, 2, pw.MARKS, 3), -99.0)
        marks[0, 0, 0], marks[0, 1, 0] = torch.tensor([100.0, 50, 0.8]), torch.tensor([-500.0, 50, 0.9])
        dots = pw._dots(marks, (0.5, 0.5), (0, 0), (200, 100))
        self.assertEqual(divmod(int(dots[0, 0].argmax()), 200), (25, 50))
        self.assertAlmostEqual(float(dots[0, 0].max()), 0.8, places=5)
        self.assertEqual(float(dots[0, 1].max()), 0)


class InTheApp(unittest.TestCase):
    def chance(self, last, reason, said=None):
        events, out = rally(last, reason)
        if said is not None:
            events = events.assign(**dict(zip(pw.TOLD, said)))
        return call_certainty.add(events, out, FPS).certainty[0]

    def test_agreeing_makes_a_call_surer_and_disagreeing_less_sure(self):
        for last, reason, near in ((NEAR_THE_LINE, "opponent_no_return", 1), (WELL_OUT, "opponent_error", -1)):
            yes, no = (self.chance(last, reason, (2 * k * near, 2 * k * near, -4, -4)) for k in (1, -1))
            self.assertGreater(yes, no + 0.1)
            self.assertGreater(yes, self.chance(last, reason))

    def test_a_rally_nobody_watched_counts_as_before(self):
        self.assertEqual(self.chance(WELL_OUT, "opponent_error", [np.nan] * 4), self.chance(WELL_OUT, "opponent_error"))

    def test_the_engine_says_where_the_ball_was(self):
        cam = phone()
        balls, people, _ = scene(cam)
        with tempfile.TemporaryDirectory() as folder:
            file = str(Path(folder) / "path.npy")
            events = point_finder.find_events(balls, people, court_matrix(cam), 3840, cam, FPS, path_to=file)
            path = np.load(file)
        self.assertGreater(len(path), events.frame.max())
        near = np.abs(path[balls.frame.to_numpy(int), :2] - balls[["pixel_x", "pixel_y"]].to_numpy(float)).max(1)
        self.assertLess(np.median(near), 2)
        self.assertTrue(set(path[:, 2]) <= {0.0, 1.0})


if __name__ == "__main__":
    unittest.main()
