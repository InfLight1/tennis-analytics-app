"""The networks as they learn (torch) and as the app computes them (play_judge) must say the same."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "Code"), str(Path(__file__).resolve().parent)]
import play_judge  # noqa: E402
import train_play_judge as tpj  # noqa: E402


class SameNetwork(unittest.TestCase):
    def test_torch_and_the_app_agree(self):
        rng = np.random.default_rng(0)
        for players, moments, slot in ((4, 9, np.arange(4)[None].repeat(6, 0)), (1, 7, rng.integers(0, 4, (6, 1)))):
            net = tpj.Judge(136, moments).eval()
            x = rng.normal(0, 1, (6, players, moments, 136)).astype(np.float32)
            there = rng.random((6, players, moments)) > 0.4
            with torch.inference_mode():
                want = net(torch.from_numpy(x), torch.from_numpy(there), torch.from_numpy(slot)).numpy()
            got = play_judge.network({k: v.numpy() for k, v in net.state_dict().items()}, x, there, slot)
            np.testing.assert_allclose(got, want, atol=1e-4)

    def test_the_time_after_a_point_that_was_right_is_no_play(self):
        import pandas as pd
        seconds = np.arange(0, 20, 1 / 8)
        m = dict(vid="v", seconds=seconds, there=np.ones((160, 4), bool), xy=np.tile([[0.0, 100], [0, 700], [2377, 100], [2377, 700]], (160, 1, 1)),
                 later=np.arange(600), fps=30)
        hits = pd.DataFrame([dict(match="v", rally=1, right=1, start=60, end=150, frame=f, side=s, x=x, y=y)
                             for f, s, x, y in ((60, "near", 10, 690), (90, "far", 2380, 90), (120, "near", 0, 110))])
        on, hit = tpj.labels(m, hits)
        self.assertEqual([on[np.abs(seconds - s).argmin()] for s in (2.5, 4.0, 7.0)], [1, 1, 0])
        self.assertTrue(np.isnan(on[[0, 36, -1]]).all())                                  # before it, just after it, long after it
        self.assertEqual(np.argwhere(hit == 1).tolist(), [[16, 1], [24, 2]])              # not the last one: maybe it was not the last
        self.assertEqual(hit[20].tolist(), [0, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
