"""A made-up match seen by a made-up phone: the 3D step must read back what was put in."""
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import ball_flight
import court_camera
import frame_copies
import point_finder
import serve_formation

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


def boxes(cam, path, start):
    px, size = cam.project(path)[0], 6.7 * cam.f / np.linalg.norm(path - cam.pos, axis=1) + 3
    return pd.DataFrame(dict(frame=start + np.arange(len(px)), pixel_x=px[:, 0], pixel_y=px[:, 1], x1=px[:, 0] - size / 2,
                             y1=px[:, 1] - size / 2, x2=px[:, 0] + size / 2, y2=px[:, 1] + size / 2, confidence=0.8))


def scene(cam, last=LONG, partners=()):
    """A serve in, a return, and a last shot by the near player: long, or a winner nobody reaches.
    partners: where the doubles partners stand."""
    legs = [((20, 450, 265), (1650, 250, 3.3), 22), ((1650, 250, 3.3), (2430, 200, 100), 18),
            ((2430, 200, 100), (500, 500, 3.3), 38), ((500, 500, 3.3), (30, 560, 90), 20)] + last
    path = np.concatenate([flight(*leg) for leg in legs] + [np.array([legs[-1][1]])])
    start = 90
    balls = boxes(cam, path, start)
    people = []
    for frame in range(start + len(path) + 60):
        for tid, (x, y, tall) in enumerate(((-20, 480, 180), (2450, 190, 180), *partners)):
            foot, head = cam.project([[x, y, 0], [x, y, tall]])[0]
            h = foot[1] - head[1]
            people.append(dict(frame=frame, track_id=tid, type="player", x1=foot[0] - h / 5, x2=foot[0] + h / 5,
                               y1=head[1], y2=foot[1], confidence=0.9))
    times = start + np.cumsum([0, 22, 18, 38, 20, last[0][2]])
    return balls, pd.DataFrame(people), times


def blurred(cam, share, extra, rallies=5):
    """Several rallies in which the ball looks `share` times its true size plus `extra` pixels."""
    every = []
    for k in range(rallies):
        balls, people, _ = scene(cam, LONG if k % 2 else WINNER)
        size = share * (balls.x2 - balls.x1 - 3) + extra
        balls = balls.assign(x1=balls.pixel_x - size / 2, x2=balls.pixel_x + size / 2,
                             y1=balls.pixel_y - size / 2, y2=balls.pixel_y + size / 2)
        every.append([d.assign(frame=d.frame + 600 * k) for d in (balls, people)])
    return [pd.concat(d, ignore_index=True) for d in zip(*every)]


def court_matrix(cam):
    import cv2
    court = np.array([[0, 0], [2377, 0], [2377, 823], [0, 823]], np.float32)
    px = cam.project(np.c_[court, np.zeros(4)])[0].astype(np.float32)
    return cv2.getPerspectiveTransform(px, court)


PARTNERS = ((900, 200, 175), (1750, 620, 175))
ALLEY = [((30, 560, 90), (2000, 890, 3.3), 34), ((2000, 890, 3.3), (2700, 1000, 60), 22)]


class BallSize(unittest.TestCase):
    """Compression and blur make the ball look bigger, differently in every video."""

    def settings(self, share, extra, rallies=5):
        """The size settings the flights were solved with in the end, and the events."""
        cam, seen, real = phone(), [], ball_flight._solve
        balls, people = blurred(cam, share, extra, rallies)
        before = dict(ball_flight.P)
        with mock.patch.object(ball_flight, "_solve", lambda *a: seen.append(dict(ball_flight.P)) or real(*a)):
            ev = point_finder.find_events(balls, people, court_matrix(cam), 3840, cam, FPS)
        self.assertEqual(ball_flight.P, before)               # the next video starts afresh
        self.assertEqual((len(seen), seen[0]["size_w"], seen[0]["size_sig"]), (2, 0, 0))      # measured without the size
        return seen[1], ev

    def test_reads_how_big_the_ball_looks_in_this_video(self):
        for share, extra in ((0.9, 7), (0.3, 12)):
            used, ev = self.settings(share, extra)
            self.assertEqual(used["size_w"], ball_flight.P["size_w"])
            for true in (5, 10, 15):
                self.assertAlmostEqual(used["size_a"] * true + used["size_b"], share * true + extra, delta=0.7 * ball_flight.P["size_tol"])
            self.assertEqual((ev.event_type == "hit").sum(), 5 * 3)

    def test_does_not_look_at_the_size_when_there_is_little_to_go_by(self):
        self.assertEqual([self.settings(0.3, 12, rallies=1)[0][k] for k in ("size_w", "size_sig")], [0, 0])


class Doubles(unittest.TestCase):
    def events(self, last, doubles=True):
        cam = phone()
        balls, people, times = scene(cam, last, PARTNERS)
        return point_finder.find_events(balls, people, court_matrix(cam), 3840, cam, FPS, doubles=doubles), times

    def test_reads_back_a_rally_with_four_players(self):
        ev, times = self.events(LONG)
        self.assertEqual(ev.event_type.tolist(), ["hit", "bounce", "hit", "bounce", "hit", "bounce"])
        self.assertEqual(ev.player_side[ev.event_type == "hit"].tolist(), ["near", "far", "near"])
        self.assertLessEqual(np.abs(ev.frame.to_numpy() - times).max(), 3)
        self.assertFalse(ev.in_bounds.iloc[-1])

    def test_the_alley_is_in_for_doubles_only(self):
        self.assertTrue(self.events(ALLEY)[0].in_bounds.iloc[-1])
        self.assertFalse(self.events(ALLEY, doubles=False)[0].in_bounds.iloc[-1])

    def test_finds_who_serves_and_who_is_at_the_ball(self):
        cam = phone()
        _, people, _ = scene(cam, partners=PARTNERS)
        team = ball_flight.team_positions(people, cam)
        back = ball_flight.deepest(team, 60)[30]
        np.testing.assert_allclose(back[:, 1], [480, 190], atol=40)
        at_net = cam.project([[1750, 620, 130]])[0]
        hitter = ball_flight.closest(team, 60, np.arange(60), np.repeat(at_net, 60, 0))[30]
        np.testing.assert_allclose(hitter[1], [1750, 620], atol=60)

    def test_a_partner_outside_the_picture_can_hit_the_ball(self):
        """Only the partner at the net is seen when the last shot is hit, and the ball not until it is well on its way."""
        cam = phone()
        balls, people, times = scene(cam, partners=PARTNERS)
        balls = balls[(balls.frame < times[4] - 4) | (balls.frame > times[4] + 25)]
        people = people[(people.track_id != 0) | (people.frame < times[3] - 25)]
        ev = point_finder.find_events(balls, people, court_matrix(cam), 3840, cam, FPS, doubles=True)
        self.assertEqual(ev.player_side[ev.event_type == "hit"].tolist(), ["near", "far", "near"])
        self.assertEqual(ev.event_type.iloc[-1], "bounce")

    def crowd(self, *standing):
        """(boxes, who each is) of people standing for 40 s, each a (place along, place across) or a function of the frame"""
        cam, rows = phone(), []
        for f in range(0, 1200, 5):
            for who, at in enumerate(standing):
                x, y = at(f) if callable(at) else at
                foot, head = cam.project([[x, y, 0], [x, y, 175]])[0]
                h = foot[1] - head[1]
                rows.append(dict(frame=f, track_id=who, x1=foot[0] - h / 5, x2=foot[0] + h / 5, y1=head[1], y2=foot[1], confidence=0.9))
        return pd.DataFrame(rows), cam

    def left_out(self, doubles, *standing):
        people, cam = self.crowd(*standing)
        return people.track_id[ball_flight.onlookers(people, cam, FPS, doubles)].value_counts().to_dict()

    def test_a_line_judge_is_no_player(self):
        judge = lambda f: (2950, 250 if f // 300 % 2 else 600)          # changes sides after every point
        self.assertEqual(self.left_out(True, (-20, 480), (900, 200), (2450, 190), (1750, 620), judge), {4: 240})
        self.assertEqual(self.left_out(False, (-20, 480), (2450, 190), judge), {2: 240})

    def test_players_are_never_left_out(self):
        self.assertEqual(self.left_out(True, (-350, 480), (900, 200), (2450, 190), (1750, 620)), {})
        self.assertEqual(self.left_out(False, (-20, 480), (2800, 1100)), {})          # far behind and wide, but nobody else is there

    @staticmethod
    def lineup(near, near_partner, far, far_partner, frames=60):
        """Four players standing still, each (distance from the net, place across), as serve_formation wants them."""
        still = lambda *v: np.tile(np.array(v, float), (frames, 1))
        return {"near": still(1188.5 - near[0], near[1]), "far": still(1188.5 + far[0], far[1]),
                "partner": np.stack([still(*near_partner), still(*far_partner)], 1)}

    def test_the_team_with_a_partner_at_the_net_serves(self):
        near = self.lineup((1250, 760), (350, 180), (1200, 100), (700, 600))
        far = self.lineup((1250, 760), (700, 180), (1200, 250), (250, 650))
        self.assertEqual([(f["side"], f["deuce"]) for f in serve_formation.formations(near)], [("near", True)])
        self.assertEqual([(f["side"], f["deuce"]) for f in serve_formation.formations(far)], [("far", True)])

    def test_partners_in_the_same_half_are_not_lined_up(self):
        self.assertEqual(serve_formation.formations(self.lineup((1250, 760), (350, 600), (1200, 100), (700, 600))), [])

    def test_no_partner_in_sight_does_not_name_a_server(self):
        tr = self.lineup((1250, 760), (350, 180), (1200, 100), (700, 600))
        tr["partner"][:] = np.nan
        self.assertEqual(serve_formation.formations(tr), [])

    def test_nobody_in_sight_is_no_lineup(self):
        tr = {k: np.full_like(v, np.nan) for k, v in self.lineup((1250, 760), (350, 180), (1200, 100), (700, 600)).items()}
        self.assertEqual(serve_formation.formations(tr), [])

    def test_one_odd_lineup_does_not_change_the_server(self):
        self.assertEqual(serve_formation._whole_games([2, 1.5, -1, 2, -2, -2, -1.5, 0.5, -2]), [1] * 4 + [-1] * 5)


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

    def test_the_toss_is_not_the_serve(self):
        """The toss is followed well, the fast serve only roughly."""
        cam = phone()
        balls, people, times = scene(cam)
        toss = flight((0, 480, 150), (20, 450, 265), 24)[:-1]
        serve = balls.frame.between(times[0], times[1])
        balls.loc[serve, ["pixel_x", "pixel_y"]] += np.random.default_rng(0).normal(0, 20, (serve.sum(), 2))
        balls = pd.concat([boxes(cam, toss, times[0] - len(toss)), balls], ignore_index=True)
        ev = point_finder.find_events(balls, people, court_matrix(cam), 3840, cam, FPS)
        self.assertEqual(ev.event_type.tolist(), ["hit", "bounce", "hit", "bounce", "hit", "bounce"])
        self.assertLessEqual(abs(ev.frame.iloc[0] - times[0]), 3)

    def test_bouncing_the_ball_before_the_serve_is_no_serve(self):
        def rally(side, x):
            return [dict(event_type="hit", player_side=side, table_x=0.0), dict(event_type="bounce", player_side="", table_x=x)]
        self.assertTrue(ball_flight._bounced_before_serving(rally("near", 170.0)))
        self.assertTrue(ball_flight._bounced_before_serving(rally("far", 2200.0)))
        self.assertFalse(ball_flight._bounced_before_serving(rally("near", 1100.0)))       # died at the net
        self.assertFalse(ball_flight._bounced_before_serving(rally("near", 1700.0)))

    def test_a_ball_that_lands_far_out_ends_the_rally(self):
        def events(x, y, sigma=10.0, seen="measured"):
            hit, spot = dict(event_type="hit"), dict(event_type="bounce", sigma_x=sigma, sigma_y=sigma, pos_source=seen)
            return [hit, dict(spot, table_x=1700.0, table_y=300.0), hit, dict(spot, table_x=x, table_y=y), hit]
        left = lambda *a, alley=0.0, **k: len(ball_flight._until_clearly_out(events(*a, **k), alley))
        self.assertEqual((left(-150.0, 400.0), left(300.0, 950.0)), (4, 4))
        self.assertEqual((left(-30.0, 400.0), left(300.0, 400.0)), (5, 5))                  # too close to the line to be sure; in
        self.assertEqual((left(-150.0, 400.0, sigma=100.0), left(-150.0, 400.0, seen="player")), (5, 5))
        self.assertEqual((left(300.0, 950.0, alley=137.0), left(300.0, 1050.0, alley=137.0)), (5, 4))    # doubles
        serve = events(-150.0, 400.0)[2:]
        self.assertEqual(ball_flight._until_clearly_out(serve), serve)                      # a serve is out by its own rules

    def test_a_ball_that_bounces_on_after_the_point_was_not_hit_again(self):
        past_the_player = [((30, 560, 90), (1750, 250, 3.3), 32), ((1750, 250, 3.3), (2500, 330, 3.3), 30),
                           ((2500, 330, 3.3), (2800, 360, 3.3), 18)]
        off_the_net = [((30, 560, 90), (1186, 480, 60), 16), ((1186, 480, 60), (1050, 470, 3.3), 11),
                       ((1050, 470, 3.3), (750, 455, 3.3), 20)]
        for last, end in ((past_the_player, "bounce"), (off_the_net, "net")):
            balls, people, times = scene(phone(), last)
            ev = point_finder.find_events(balls, people, court_matrix(phone()), 3840, phone(), FPS)
            self.assertEqual((ev.event_type == "hit").sum(), 3)
            self.assertEqual(ev.event_type.iloc[-1], end)
            self.assertAlmostEqual(ev.frame.iloc[-1], times[-1], delta=2)

    def test_the_next_serve_may_come_while_the_last_ball_has_only_just_stopped(self):
        """The pause counts from the end of the point, not from the ball's last bounce at the fence."""
        cam = phone()
        rolls_on = [((30, 560, 90), (1750, 250, 3.3), 32), ((1750, 250, 3.3), (2500, 330, 3.3), 30),
                    ((2500, 330, 3.3), (2800, 360, 3.3), 25)]
        first, second = scene(cam, rolls_on), scene(cam)
        served = first[2][-1] + 85                                                     # 2.8 s after the winner, 1 s after the ball
        later = served - second[2][0]
        balls = pd.concat([first[0], second[0].assign(frame=second[0].frame + later)], ignore_index=True)
        people = pd.concat([first[1][first[1].frame < served - 30], second[1].assign(frame=second[1].frame + later)
                            [lambda d: d.frame >= served - 30]], ignore_index=True)
        ev = point_finder.find_events(balls, people, court_matrix(cam), 3840, cam, FPS)
        self.assertEqual([(r.event_type == "hit").sum() for _, r in ev.groupby("rally_id")], [3, 3])
        self.assertAlmostEqual(ev[ev.rally_id == ev.rally_id.max()].frame.iloc[0], served, delta=3)

    def test_a_ball_that_flies_back_over_the_player_was_hit_by_the_other_side(self):
        """The far partner reaches over and knocks the ball back from the net, right where the near partner stands."""
        cam = phone()
        balls, people, _ = scene(cam, [((30, 560, 90), (1230, 400, 150), 26), ((1230, 400, 150), (300, 1000, 3.3), 45)],
                                 [(1100, 400, 180), (1500, 650, 180)])
        ev = point_finder.find_events(balls, people, court_matrix(cam), 3840, cam, FPS, doubles=True)
        self.assertEqual(ev.player_side[ev.event_type == "hit"].tolist(), ["near", "far", "near", "far"])

    def test_how_far_the_ball_is_out_of_reach(self):
        cam = phone()
        foot, head = cam.project([[-20, 480, 0], [-20, 480, 180]])[0]
        tall, x = foot[1] - head[1], foot[0]
        box = dict(x1=x - 50, x2=x + 50, y1=head[1], y2=foot[1])
        people = pd.DataFrame([dict(frame=f, **box) for f in range(0, 41)])
        ball = np.array([[x, head[1] + 10], [x + 50 + 2 * tall, head[1] + 10], [x + 50 + 2 * tall, head[1] + 10]])
        off = ball_flight.out_of_reach(people, cam, np.array([10, 20, 60]), ball, 70)
        np.testing.assert_allclose(off[[10, 12, 20], 0], [0, 0, 2], atol=1e-6)      # in the box, just after, two heights off
        self.assertTrue(np.isnan(off[[5, 60], 0]).all())                            # no ball seen, no player seen
        self.assertTrue(np.isnan(off[:, 1]).all())                                  # nobody at the far end

    def test_a_ball_hidden_behind_the_player_does_not_split_the_rally(self):
        """Nothing is seen between the bounce at the near player's feet and the hit after it."""
        cam = phone()
        balls, people, times = scene(cam)
        balls = balls[(balls.frame <= times[3] - 3) | (balls.frame >= times[4] + 6)]
        ev = point_finder.find_events(balls, people, court_matrix(cam), 3840, cam, FPS)
        self.assertEqual(ev.rally_id.nunique(), 1)
        self.assertEqual(ev.event_type.tolist(), ["hit", "bounce", "hit", "bounce", "hit", "bounce"])
        self.assertLessEqual(np.abs(ev.frame.to_numpy() - times).max(), 4)

    def test_play_goes_on_after_a_shot_nobody_could_follow(self):
        """The return is lost on its way back, bounce and all, and seen again once the near player has hit it."""
        cam = phone()
        balls, people, times = scene(cam)
        balls = balls[(balls.frame < times[2] + 25) | (balls.frame > times[4] + 1)]
        ev = point_finder.find_events(balls, people, court_matrix(cam), 3840, cam, FPS)
        self.assertEqual(ev.rally_id.nunique(), 1)
        hits = ev[ev.event_type == "hit"]
        self.assertEqual(hits.player_side.tolist(), ["near", "far", "near"])
        self.assertGreater(hits.table_x.iloc[1], 1900)                    # the far hit, not the place of the next one
        self.assertEqual(ev.event_type.tolist(), ["hit", "bounce", "hit", "bounce", "hit", "bounce"])
        self.assertLess(abs(ev.frame.iloc[3] - times[3]), 6)              # where the lost shot must have come down

    def test_a_ball_that_bounces_up_over_the_tape_was_not_a_net_ball(self):
        cam = phone()
        balls, people, times = scene(cam, WINNER)
        ev = point_finder.find_events(balls, people, court_matrix(cam), 3840, cam, FPS)
        self.assertEqual(ev.event_type.iloc[-1], "bounce")
        self.assertTrue(ev.in_bounds.iloc[-1])
        self.assertLessEqual(abs(ev.frame.iloc[-1] - times[-1]), 3)
        fl_times = np.array([times[-1], times[-1] + 27])
        self.assertEqual(self._over_tape(balls, cam, fl_times), [True, False])

    @staticmethod
    def _seen(path, cam, hide=lambda frame: False, extra=None):
        """Flights of one path that starts at frame 100, without the frames that hide() names."""
        balls = boxes(cam, path, 100)
        balls = balls[~balls.frame.map(hide)]
        if extra is not None:
            balls = pd.concat([balls, boxes(cam, *extra)], ignore_index=True).sort_values("frame", ignore_index=True)
        f, p = ball_flight.ball_arrays(balls)
        return ball_flight.Flights(cam, ball_flight.candidate_boxes(balls, f, p), FPS, np.full((400, 2, 2), np.nan))

    def test_a_flight_in_an_unevenly_timed_video_fits_when_the_times_are_known(self):
        """60 pictures a second saved as 25: each picture is up to 0.4 of a picture early or late."""
        cam = phone()
        late = np.array([0.0, 0.4, -0.2, 0.2, -0.4])[np.arange(400) % 5]
        path = flight((30, 560, 90), (2000, 300, 3.3), 45)
        k = np.arange(1, 44)
        path = np.stack([np.interp(k + late[100 + k], np.arange(45), path[:, c]) for c in range(3)], 1)
        balls = boxes(cam, path, 101)
        f, p = ball_flight.ball_arrays(balls)
        fits = []
        for known in (late, None):
            fl = ball_flight.Flights(cam, ball_flight.candidate_boxes(balls, f, p), FPS, np.full((400, 2, 2), np.nan), late=known)
            fits.append(fl.solve(*(np.array([v]) for v in (100, 145, ball_flight.HN, ball_flight.BF)))["frame_gain"].sum())
        self.assertGreater(fits[0], 41)                                   # of 43 balls
        self.assertLess(fits[1], fits[0] - 8)

    def test_a_lob_that_leaves_the_picture_is_read_where_it_lands(self):
        """A far player's lob is out of sight for most of its flight; only its landing is seen."""
        cam = phone()
        path = np.concatenate([flight((2450, 400, 100), (60, 380, 3.3), 60), flight((60, 380, 3.3), (-330, 380, 150), 16)])
        fl = self._seen(path, cam, lambda frame: 104 <= frame <= 150)
        frame, x, y, _ = ball_flight.seen_landing(fl, 100, "far", 300)
        self.assertLessEqual(abs(frame - 160), 1)
        self.assertLess(np.hypot(x - 60, y - 380), 25)
        self.assertIsNone(ball_flight.seen_landing(fl, 100, "far", 300, expected=130))     # far too late: a second bounce

    def test_a_landing_is_read_although_its_lowest_frames_are_missing(self):
        cam = phone()
        path = np.concatenate([flight((30, 560, 90), (2600, 300, 3.3), 45), flight((2600, 300, 3.3), (2950, 270, 60), 14)])
        fl = self._seen(path, cam, lambda frame: 144 <= frame <= 146)
        frame, x, y, _ = ball_flight.seen_landing(fl, 100, "near", 300)
        self.assertLessEqual(abs(frame - 145), 1)
        self.assertGreater(x, 2377 + 60)                                  # long, and the picture shows it

    def test_another_ball_that_bounces_is_not_the_landing(self):
        """The shot is lost at once; a ball from the next court bounces in the picture."""
        cam = phone()
        other = np.concatenate([flight((2400, 1500, 150), (1900, 1450, 3.3), 20), flight((1900, 1450, 3.3), (1500, 1400, 60), 16)])
        fl = self._seen(flight((30, 560, 90), (2300, 400, 3.3), 45), cam, lambda frame: frame > 104, (other, 125))
        self.assertIsNone(ball_flight.seen_landing(fl, 100, "near", 300))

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

    def test_a_ball_that_dribbles_down_the_net_did_not_land_behind_it(self):
        """The last shot seems to come down just past the net. Where the ball rolls afterwards tells on which side it is."""
        cam = phone()
        balls, people, times = scene(cam, [((30, 560, 90), (1260, 500, 3.3), 26)])
        for rolls, last in (((1175, 1120), "net"), ((1270, 1400), "bounce")):
            path = np.c_[np.linspace(*rolls, 40), np.full(40, 500), np.full(40, 3.3)]
            seen = pd.concat([balls[balls.frame <= times[-1]], boxes(cam, path, times[-1] + 2)], ignore_index=True)
            self.assertEqual(self._ends(seen, people, cam)[-2:], ["hit", last], rolls)

    def test_which_side_of_the_net_the_ball_lies_on(self):
        cam = phone()

        def stayed(side, x, rolls, frames=40, across=500, before=0):
            path = np.c_[np.linspace(*rolls, frames), np.linspace(500, across, frames), np.full(frames, 3.3)]
            balls = boxes(cam, path, 102)
            if before:
                balls = pd.concat([boxes(cam, np.tile(path[0], (before, 1)), 102 - before), balls])

            class Seen:
                fps, every = FPS, (balls.frame.to_numpy(), balls[["pixel_x", "pixel_y"]].to_numpy())
            Seen.cam = cam
            return ball_flight.stayed_on_own_side(Seen, side, 100, x, 500)

        self.assertTrue(stayed("near", 1260, (1175, 1120)))
        self.assertTrue(stayed("far", 1120, (1200, 1260)))
        self.assertFalse(stayed("near", 1260, (1270, 1400)))                 # it went over
        self.assertFalse(stayed("far", 1120, (1110, 1000)))
        self.assertFalse(stayed("near", 1260, (1175, 1120), frames=8))        # hardly seen
        self.assertFalse(stayed("near", 1260, (1175, 1120), across=100))      # rolls away too fast: another ball
        self.assertFalse(stayed("near", 1800, (1175, 1120)))                  # that shot was far over the net
        self.assertTrue(stayed("near", 1260, (1160, 1160)))
        self.assertFalse(stayed("near", 1260, (1160, 1160), before=60))       # that ball lay there all the time

    @staticmethod
    def _ends(balls, people, cam):
        return point_finder.find_events(balls, people, court_matrix(cam), 3840, cam, FPS).event_type.tolist()

    @staticmethod
    def _over_tape(balls, cam, times):
        """The rule on its own: seen above the tape after the bounce, not after the ball is gone."""
        class Seen:
            f, px, fps, alley = balls.frame.to_numpy(), balls[["pixel_x", "pixel_y"]].to_numpy(), FPS, 0.0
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
        f, px = ball_flight.ball_arrays(balls[balls.frame < 600])
        times = ball_flight.candidate_times(f, px, f.astype(float))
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

    def test_spacing_that_wobbles(self):
        """24 pictures a second saved as 30, as in a real phone video: one copy in five, but not every fifth."""
        steps = np.random.default_rng(0).uniform(3, 4, 149)
        steps[np.cumsum([4, 5, 4, 6, 4, 6, 4, 5, 6, 4, 6, 5, 4, 6, 5, 4, 6, 4, 6, 5, 4, 6, 5, 4, 6, 4, 6, 5])] = 0.3
        self.assertEqual(frame_copies.spacing(steps), 5)

    def test_rare_copies_stay(self):
        """ffmpeg can take out one picture in 2 to 6. One in 7 or 10 must not pass for one in 6."""
        for n in (7, 10):
            steps = np.random.default_rng(0).uniform(3, 4, 149)
            steps[n - 1::n] = 0.3
            self.assertIsNone(frame_copies.spacing(steps), n)


if __name__ == "__main__":
    unittest.main()
