"""Run: .venv/Scripts/python Training/test_main_view.py"""
import unittest

import numpy as np

import main_view as mv

FPS = mv.LOOK_FPS


def match(moves):
    """Pictures of an empty court with one player, whose place (row, column) is given per picture; None: another camera."""
    rng = np.random.default_rng(0)
    court = np.linspace(80, 120, mv.LOOK[0]) * np.ones((mv.LOOK[1], 1))
    look = court + rng.normal(0, 2, (len(moves), *court.shape))
    for picture, place in zip(look, moves):
        if place is not None:
            y, x = (int(q) for q in place)
            picture[y:y + 20, x:x + 10] = 230
    return look.clip(0, 255).astype(np.uint8), np.array([m is not None for m in moves])


def rally(seconds, speed=1.0, start=0.0, wave=1.0, x=90):
    t = start + np.arange(int(seconds * FPS / speed)) / FPS * speed
    return [(50 + 8 * np.sin(1.3 * wave * q), x + 20 * np.sin(wave * q)) for q in t]


class MainCamera(unittest.TestCase):
    def test_the_court_is_known_in_every_light_and_a_long_title_card_is_not_it(self):
        fps, rng = 2, np.random.default_rng(0)
        w, h = mv.SMALL
        rows, cols = np.mgrid[:h, :w]
        lines = 60.0 * ((rows % 11 == 5) | ((cols + rows // 3) % 13 == 6))
        bright, shadow = 100 + lines, 100 + lines * 0.6 - 60 * (cols < 30)
        card = np.where((cols > 15) & (cols < 65) & (rows > 3), 60 + 90 * (rows % 4 < 2), bright)
        face = 120 + 80 * np.sin(cols / 7 + rows / 5)
        scenes = [(card, 900)]                             # seconds; then 20 minutes of points and close-ups, the sun going down
        for k in range(60):
            scenes += [(bright + (shadow - bright) * k / 59, 12), (face, 8)]
        small = np.concatenate([[q.ravel()] * s * fps for q, s in scenes])
        small = (small + rng.normal(0, 3, small.shape)).clip(0, 255).astype(np.uint8)
        court = np.concatenate([[i % 2 == 1] * s * fps for i, (_, s) in enumerate(scenes)])
        on = mv.on_main_view(small, fps)
        self.assertFalse((on & ~court).any())
        self.assertGreater(on.sum(), 0.85 * court.sum())


class Replays(unittest.TestCase):
    def test_a_slow_replay_of_the_point_is_found(self):
        moves = rally(20) + [None] * 40 + rally(5, 0.7, start=12) + [None] * 10 + rally(12, wave=1.7, x=60)
        look, on = match(moves)
        start = 20 * FPS + 40
        self.assertEqual(mv.replays(look, on), [(start, start + int(5 * FPS / 0.7))])

    def test_the_next_point_is_no_replay(self):
        look, on = match(rally(20) + [None] * 40 + rally(8, start=3, wave=1.7, x=60) + [None] * 10 + rally(8, start=1, x=130))
        self.assertEqual(mv.replays(look, on), [])

    def test_a_court_where_nobody_moves_is_no_replay(self):
        look, on = match([(50, 90)] * 200 + [None] * 40 + [(50, 90)] * 80)
        self.assertEqual(mv.replays(look, on), [])


if __name__ == "__main__":
    unittest.main()
