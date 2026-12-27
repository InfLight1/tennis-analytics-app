"""A made-up match with another one on the next court: only the other one's balls are left out."""
import unittest

import numpy as np
import pandas as pd

import next_court
from test_ball_flight import WINNER, boxes, flight, phone

SERVE_AND_RETURN = [((20, 450, 265), (1650, 250, 3.3), 22), ((1650, 250, 3.3), (2430, 200, 100), 18),
                    ((2430, 200, 100), (500, 500, 3.3), 38), ((500, 500, 3.3), (30, 560, 90), 20)]


def rally(cam, shift, start):
    path = np.concatenate([flight(*leg) for leg in SERVE_AND_RETURN + WINNER]) + [0, shift, 0]
    seen = boxes(cam, path, start)
    return seen[(seen.pixel_x > 0) & (seen.pixel_x < cam.size[0]) & (seen.pixel_y > 0) & (seen.pixel_y < cam.size[1])]


def match(cam, neighbour, rallies=4):
    parts = [rally(cam, 0, 60 + 400 * k).assign(ours=True) for k in range(rallies)]
    if neighbour:
        parts += [rally(cam, neighbour, 100 + 400 * k).assign(ours=False) for k in range(rallies)]
    return pd.concat(parts).sort_values("frame", kind="stable").reset_index(drop=True)


class NextCourt(unittest.TestCase):
    def test_the_match_next_door_is_left_out_and_ours_stays(self):
        cam = phone()
        for shift in (1580, -1580, 1470, 1800):            # courts are not all equally far apart
            balls = match(cam, shift)
            out = next_court.left_out(balls, cam)
            self.assertGreater((~balls.ours).sum(), 150, "the neighbour is in the picture")
            self.assertLess(out[balls.ours].mean(), 0.02, shift)
            self.assertGreater(out[~balls.ours].mean(), 0.8, shift)

    def test_nothing_is_left_out_when_nobody_plays_next_door(self):
        cam = phone()
        self.assertLess(next_court.left_out(match(cam, None), cam).mean(), 0.02)

    def test_too_few_balls_to_learn_their_size(self):
        cam = phone()
        self.assertFalse(next_court.left_out(match(cam, 1580).head(100), cam).any())


if __name__ == "__main__":
    unittest.main()
