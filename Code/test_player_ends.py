"""Who is at which end, by the looks of the players. Run: python test_player_ends.py"""
import unittest

import numpy as np

import player_ends

ENDS = np.array([0] * 7 + [1] * 12 + [0] * 12 + [1] * 9, bool)
RESTS = np.where(np.r_[False, np.diff(ENDS.astype(int)) != 0], 90.0, 20.0)


def looks(ends, seed=1, alike=False, light=0.0, noise=0.5):
    """(near, far) looks of every rally: two players, the end itself, light that slowly changes, and chance"""
    rng = np.random.default_rng(seed)
    one, other, near_end, far_end, sun = rng.normal(0, 1, (5, player_ends.NUMBERS))
    other = one if alike else other
    day = light * np.linspace(-1, 1, len(ends))[:, None] * sun
    near = np.where(ends[:, None], other, one) + 3 * near_end + day
    far = np.where(ends[:, None], one, other) + 3 * far_end - day
    return [x + rng.normal(0, noise, x.shape) for x in (near, far)]


class Ends(unittest.TestCase):
    def check(self, near, far, rest=RESTS, ends=ENDS):
        chance, trade = player_ends.trade_places(near, far, rest)
        self.assertEqual((chance > 0.5).tolist(), ends.tolist())
        return trade

    def test_players_change_ends_three_times(self):
        self.assertGreater(self.check(*looks(ENDS)), player_ends.CLEAR_TRADE)

    def test_the_light_changes_slowly_at_the_same_time(self):
        self.check(*looks(ENDS, light=1.0))

    def test_a_player_out_of_sight_for_some_rallies(self):
        near, far = looks(ENDS)
        far[9:13] = near[22] = np.nan
        self.check(near, far)

    def test_rests_cut_out_of_the_video(self):
        self.check(*looks(ENDS), rest=np.full(len(ENDS), 2.0))

    def test_nobody_changes_ends(self):
        for seed in range(5):
            _, trade = player_ends.trade_places(*looks(np.zeros(40, bool), seed), np.full(40, 20.0))
            self.assertLess(trade, 0.3)

    def test_dressed_alike_is_not_believed(self):
        _, trade = player_ends.trade_places(*looks(ENDS, alike=True), RESTS)
        self.assertLess(trade, 0.3)

    def test_too_little_to_see(self):
        near, far = looks(ENDS)
        self.assertIsNone(player_ends.trade_places(near[:5], far[:5], RESTS[:5]))
        far[4:] = np.nan
        self.assertIsNone(player_ends.trade_places(near, far, RESTS))
        self.assertIsNone(player_ends.chances(None, None, None, 30, None, False, None))


if __name__ == "__main__":
    unittest.main()
