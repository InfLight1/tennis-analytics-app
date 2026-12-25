import unittest

import numpy as np

import frame_timing


def ball(t):
    """A ball crossing a 4K picture, 30 pictures a second."""
    return np.stack([400 + 38.0 * t, 1500 - 26.0 * t + 0.35 * t * t], 1)


SAVED_AS_25 = np.array([0.0, 0.4, -0.2, 0.2, -0.4])          # 60 pictures a second saved as 25


class PictureTimes(unittest.TestCase):
    def setUp(self):
        self.f = np.arange(100, 180)
        self.noise = np.random.default_rng(0).normal(0, 0.8, (80, 2))

    def test_an_evenly_timed_video_is_left_alone(self):
        self.assertEqual(list(frame_timing.pattern(self.f, ball(self.f - 100.0) + self.noise)), [0.0])

    def test_a_bounce_is_not_uneven_timing(self):
        px = ball(self.f - 100.0) + self.noise
        px[40:, 1] = 2 * px[40, 1] - px[40:, 1]
        self.assertEqual(list(frame_timing.pattern(self.f, px)), [0.0])

    def test_the_repeating_pattern_is_found(self):
        found = frame_timing.pattern(self.f, ball(self.f - 100.0 + SAVED_AS_25[self.f % 5]) + self.noise)
        self.assertEqual(len(found), 5)
        np.testing.assert_allclose(found, SAVED_AS_25, atol=0.08)

    def test_each_stretch_has_its_own(self):
        g = self.f + 200
        late = frame_timing.lateness([(self.f, ball(self.f - 100.0) + self.noise),
                                      (g, ball(g - 300.0 + SAVED_AS_25[g % 5]) + self.noise)], 400)
        self.assertEqual(np.abs(late[:230]).max(), 0)
        np.testing.assert_allclose(late[300:380], SAVED_AS_25[g % 5], atol=0.08)

    def test_too_few_balls(self):
        for n in (1, 3):
            self.assertEqual(list(frame_timing.pattern(self.f[:n], ball(self.f[:n] - 100.0))), [0.0])


if __name__ == "__main__":
    unittest.main()
