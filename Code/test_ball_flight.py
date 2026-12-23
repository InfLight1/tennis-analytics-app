"""A made-up match seen by a made-up phone: the 3D step must read back what was put in."""
import unittest

import numpy as np
import pandas as pd

import ball_flight
import court_camera
import frame_copies
import point_finder

FPS = 30


def phone(size=(3840, 2160)):
    """2 m up, 6.5 m behind the baseline, looking at the net."""
    f, pos = 2000.0, np.array([-650.0, 411.5, 200.0])
    fwd = np.array([1.0, 0.0, 0.12])
    fwd /= np.linalg.norm(fwd)                       # (X, Y, -Z), the camera module's internal frame
    right = np.array([0.0, 1.0, 0.0])
    R = np.stack([right, np.cross(fwd, right), fwd])
    import cv2
    return court_camera.Camera(f, cv2.Rodrigues(R)[0], -R @ (pos * (1, 1, -1)), 0, 0, size)


def flight(p0, p1, frames):
    """Positions of a ball hit from p0 that reaches p1 after `frames` frames, slowed by the air."""
    from scipy.optimize import fsolve
    p0, p1, steps = np.array(p0, float), np.array(p1, float), 10

    def fly(v):
        p, out = p0.copy(), []
        for i in range(frames * steps):
            if i % steps == 0:
                out.append(p.copy())
            v = v + (np.array([0, 0, -981.0]) - 1.9e-4 * np.linalg.norm(v) * v) / (FPS * steps)
            p = p + v / (FPS * steps)
        return p, np.array(out)

    return fly(fsolve(lambda v: fly(v)[0] - p1, (p1 - p0) * FPS / frames + [0, 0, 300]))[1]


LONG = [((30, 560, 90), (2560, 400, 3.3), 45)]
WINNER = [((30, 560, 90), (1750, 250, 3.3), 32), ((1750, 250, 3.3), (2700, 150, 60), 28)]


def scene(cam, last=LONG):
    """A serve in, a return, and a last shot by the near player: long, or a winner nobody reaches."""
    legs = [((20, 450, 265), (1650, 250, 3.3), 22), ((1650, 250, 3.3), (2430, 200, 100), 18),
            ((2430, 200, 100), (500, 500, 3.3), 38), ((500, 500, 3.3), (30, 560, 90), 20)] + last
    path = np.concatenate([flight(*leg) for leg in legs] + [np.array([legs[-1][1]])])
    start = 90
    px, _ = cam.project(path)
    size = 6.7 * cam.f / np.linalg.norm(path - cam.pos, axis=1) + 3
    balls = pd.DataFrame(dict(frame=start + np.arange(len(px)), pixel_x=px[:, 0], pixel_y=px[:, 1], x1=px[:, 0] - size / 2,
                              y1=px[:, 1] - size / 2, x2=px[:, 0] + size / 2, y2=px[:, 1] + size / 2, confidence=0.8))
    people = []
    for frame in range(start + len(px) + 60):
        for tid, (x, y, tall) in enumerate(((-20, 480, 180), (2450, 190, 180))):
            foot, head = cam.project([[x, y, 0], [x, y, tall]])[0]
            h = foot[1] - head[1]
            people.append(dict(frame=frame, track_id=tid, type="player", x1=foot[0] - h / 5, x2=foot[0] + h / 5,
                               y1=head[1], y2=foot[1], confidence=0.9))
    times = start + np.cumsum([0, 22, 18, 38, 20, last[0][2]])
    return balls, pd.DataFrame(people), times


def court_matrix(cam):
    import cv2
    court = np.array([[0, 0], [2377, 0], [2377, 823], [0, 823]], np.float32)
    px = cam.project(np.c_[court, np.zeros(4)])[0].astype(np.float32)
    return cv2.getPerspectiveTransform(px, court)


class BallFlight(unittest.TestCase):
    def test_reads_back_a_made_up_rally(self):
        cam = phone()
        balls, people, times = scene(cam)
        ev = point_finder.find_events(balls, people, court_matrix(cam), 3840, cam, FPS)
        self.assertEqual(ev.event_type.tolist(), ["hit", "bounce", "hit", "bounce", "hit", "bounce"])
        self.assertEqual(ev.player_side[ev.event_type == "hit"].tolist(), ["near", "far", "near"])
        self.assertLessEqual(np.abs(ev.frame.to_numpy() - times).max(), 3)
        first = ev[ev.event_type == "bounce"].iloc[0]
        self.assertLess(np.hypot(first.table_x - 1650, first.table_y - 250), 60)
        self.assertEqual(ev.in_bounds[ev.event_type == "bounce"].tolist(), [True, True, False])
        self.assertTrue((ev.formation_side == "near").all())

    def test_a_ball_hidden_behind_the_player_does_not_split_the_rally(self):
        """Nothing is seen between the bounce at the near player's feet and the hit after it."""
        cam = phone()
        balls, people, times = scene(cam)
        balls = balls[(balls.frame <= times[3] - 3) | (balls.frame >= times[4] + 6)]
        ev = point_finder.find_events(balls, people, court_matrix(cam), 3840, cam, FPS)
        self.assertEqual(ev.rally_id.nunique(), 1)
        self.assertEqual(ev.event_type.tolist(), ["hit", "bounce", "hit", "bounce", "hit", "bounce"])
        self.assertLessEqual(np.abs(ev.frame.to_numpy() - times).max(), 4)

    def test_a_ball_that_bounces_up_over_the_tape_was_not_a_net_ball(self):
        cam = phone()
        balls, people, times = scene(cam, WINNER)
        ev = point_finder.find_events(balls, people, court_matrix(cam), 3840, cam, FPS)
        self.assertEqual(ev.event_type.iloc[-1], "bounce")
        self.assertTrue(ev.in_bounds.iloc[-1])
        self.assertLessEqual(abs(ev.frame.iloc[-1] - times[-1]), 3)
        fl_times = np.array([times[-1], times[-1] + 27])
        self.assertEqual(self._over_tape(balls, cam, fl_times), [True, False])

    def test_a_lob_that_leaves_the_picture_is_read_where_it_lands(self):
        """A far player's lob is out of sight for most of its flight; only its landing is seen."""
        cam = phone()
        path = np.concatenate([flight((2450, 400, 100), (60, 380, 3.3), 60), flight((60, 380, 3.3), (-330, 380, 150), 16)])
        px, size = cam.project(path)[0], 6.7 * cam.f / np.linalg.norm(path - cam.pos, axis=1) + 3
        balls = pd.DataFrame(dict(frame=100 + np.arange(len(px)), pixel_x=px[:, 0], pixel_y=px[:, 1], x1=px[:, 0] - size / 2,
                                  y1=px[:, 1] - size / 2, x2=px[:, 0] + size / 2, y2=px[:, 1] + size / 2, confidence=0.8))
        balls = balls[(balls.frame < 104) | (balls.frame > 150)]
        f, p = ball_flight.ball_arrays(balls)
        fl = ball_flight.Flights(cam, ball_flight.candidate_boxes(balls, f, p), FPS, np.full((400, 2, 2), np.nan))
        frame, after = ball_flight.seen_landing(fl, 100, 300)
        self.assertLessEqual(abs(frame - 160), 1)
        spot, sigma = ball_flight._bounce_spot(None, after, fl, frame)
        self.assertLess(np.hypot(spot[0] - 60, spot[1] - 380), 25)
        self.assertIsNone(ball_flight.seen_landing(fl, 100, 300, expected=130))      # far too late: a second bounce

    def test_a_shot_ends_in_the_net_only_if_the_ball_is_seen_there(self):
        """The near player's low last shot is lost on its way to the net."""
        cam = phone()
        balls, people, times = scene(cam, [((30, 560, 90), (1300, 500, 3.3), 20)])
        lost = balls[balls.frame <= times[-2] + 14]
        self.assertEqual(self._ends(lost, people, cam)[-1], "hit")
        at_net = cam.project([[1150, 505, 3.3]])[0][0]
        rest = pd.DataFrame(dict(frame=times[-2] + np.arange(24, 74), pixel_x=at_net[0], pixel_y=at_net[1], x1=at_net[0] - 7,
                                 y1=at_net[1] - 7, x2=at_net[0] + 7, y2=at_net[1] + 7, confidence=0.8))
        self.assertEqual(self._ends(pd.concat([lost, rest], ignore_index=True), people, cam)[-1], "net")

    @staticmethod
    def _ends(balls, people, cam):
        return point_finder.find_events(balls, people, court_matrix(cam), 3840, cam, FPS).event_type.tolist()

    @staticmethod
    def _over_tape(balls, cam, times):
        """The rule on its own: seen above the tape after the bounce, not after the ball is gone."""
        class Seen:
            f, px, fps = balls.frame.to_numpy(), balls[["pixel_x", "pixel_y"]].to_numpy(), FPS
        Seen.cam = cam
        return ball_flight._over_tape(Seen, times).tolist()

    def test_smaller_video_gives_the_same_events(self):
        cam = phone()
        balls, people, _ = scene(cam)
        full = point_finder.find_events(balls, people, court_matrix(cam), 3840, cam, FPS)
        half_b, half_p = balls.copy(), people.copy()
        half_b[["pixel_x", "pixel_y", "x1", "y1", "x2", "y2"]] /= 2
        half_p[["x1", "y1", "x2", "y2"]] /= 2
        half = point_finder.find_events(half_b, half_p, court_matrix(cam) @ np.diag([2.0, 2.0, 1.0]), 1920, cam, FPS)
        self.assertEqual(full.frame.tolist(), half.frame.tolist())

    def test_sharing_the_work_gives_the_same_events(self):
        """Two stretches of play, the first too long for one batch."""
        cam = phone()
        balls, people, _ = scene(cam)
        balls = pd.concat([balls.assign(frame=balls.frame + k) for k in (0, 190, 600)], ignore_index=True)
        people = pd.concat([people.assign(frame=people.frame + k) for k in range(0, 1000, int(people.frame.max()) + 1)])
        times = ball_flight.candidate_times(*ball_flight.ball_arrays(balls[balls.frame < 600]))
        self.assertGreater(len(ball_flight.time_pairs(times, FPS)[0]), ball_flight.BATCH)
        alone, shared = (point_finder.find_events(balls, people, court_matrix(cam), 3840, cam, FPS, workers=w) for w in (1, 2))
        pd.testing.assert_frame_equal(alone, shared)

    def test_ball_on_the_next_court_is_left_out(self):
        cam = phone()
        P = np.array([[1200.0, 400.0, 100.0], [1200.0, 2400.0, 100.0]])
        px = cam.project(P)[0]
        size = 6.7 * cam.f / np.linalg.norm(P - cam.pos, axis=1) + 3
        self.assertEqual(ball_flight.over_our_court(cam, px, size).tolist(), [True, False])

    def test_camera_from_the_court_matrix(self):
        cam = phone()
        H = np.diag([0.5, 0.5, 1.0]) @ np.linalg.inv(court_matrix(cam))
        found = court_camera.from_homography(H / H[2, 2], (3840, 2160))
        self.assertLess(np.abs(found.pos - cam.pos).max(), 10)


class FrameCopies(unittest.TestCase):
    def test_spacing(self):
        rng = np.random.default_rng(0)
        steps = rng.uniform(3, 4, 149)
        self.assertIsNone(frame_copies.spacing(steps))
        steps[4::5] = 0.3
        self.assertEqual(frame_copies.spacing(steps), 5)


if __name__ == "__main__":
    unittest.main()
