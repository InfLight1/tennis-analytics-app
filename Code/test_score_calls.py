"""Hearing the score between points. Run: python test_score_calls.py"""
import json
import unittest

import numpy as np
import pandas as pd
import torch

import score_calls
import score_reader
import whisper_model
from test_score_reader import match

FPS = 30.0


def rallies(n=8, every_s=20.0, lasts_s=5.0):
    """n rallies of a hit and a bounce"""
    return pd.DataFrame([dict(rally_id=k, frame=int((10 + k * every_s + dt) * FPS), event_type=what)
                         for k in range(n) for dt, what in ((0, "hit"), (lasts_s, "bounce"))])


def silence(seconds):
    t = np.arange(0, seconds, score_calls.EVERY_S)
    return pd.DataFrame(np.full((len(t), len(score_calls.KEYS)), -6.0), columns=[str(i) for i in range(len(score_calls.KEYS))]).assign(second=t)


class HeardTest(unittest.TestCase):
    def test_a_called_score_reaches_the_point_after_it(self):
        pieces = silence(180)
        pieces.loc[pieces.second == 60.0, str(score_calls.KEYS.index((2, 1)))] = -0.1       # between rally 2 (50-55 s) and 3 (70 s)
        ev = score_calls.add(rallies(), pieces, FPS)
        said = {r: score_calls.fits(score_calls.together(h)) for r, h in ev.groupby("rally_id").heard}
        best = {r: max(f, key=f.get) for r, f in said.items()}
        self.assertEqual(best[3], (2, 1))
        self.assertGreater(said[3][2, 1], 1.4)
        self.assertLess(said[4][2, 1], 1)

    def test_talking_during_a_rally_is_not_listened_to(self):
        pieces = silence(180)
        pieces.loc[pieces.second == 72.5, str(score_calls.KEYS.index((2, 1)))] = -0.1
        ev = score_calls.add(rallies(), pieces, FPS)
        for _, h in ev.groupby("rally_id").heard:
            self.assertEqual(len(set(score_calls.fits(score_calls.together(h)).values())), 1)

    def test_advantage_can_be_either_players(self):
        pieces = silence(180)
        pieces.loc[pieces.second == 60.0, str(score_calls.KEYS.index((4, 3)))] = -0.1
        ev = score_calls.add(rallies(), pieces, FPS)
        said = score_calls.fits(score_calls.together(ev[ev.rally_id == 3].heard))
        self.assertEqual(said[3, 4], said[4, 3])

    def test_a_video_without_sound_changes_nothing(self):
        ev = rallies()
        pd.testing.assert_frame_equal(score_calls.add(ev, silence(0), FPS), ev)
        self.assertIsNone(score_calls.together([np.nan, None]))
        self.assertIsNone(score_calls.fits(np.nan))

    def test_what_was_played_in_between_counts_too(self):
        a, b = ([2, *[1.0] * len(score_calls.KEYS)], [1, *[4.0] * len(score_calls.KEYS)])
        n, *said = json.loads(score_calls.together([json.dumps(a), None, json.dumps(b)]))
        self.assertEqual((n, said[0]), (3, 5.0))


class ScoreStepTest(unittest.TestCase):
    def setUp(self):
        self.points, self.scores = match(), []
        a = b = 0
        for p, after in zip(self.points, [*self.points[1:], None]):
            self.scores.append((a, b))
            server_won = p["near_won"] == p["near_serves"]
            a, b = a + server_won, b + (not server_won)
            if after is None or p["near_serves"] != after["near_serves"] or p["swapped"] != after["swapped"]:
                a = b = 0
            elif a == b == 4:
                a = b = 3

    def called(self, scores):
        """The readings with these scores called before the points, each a little unclear"""
        out = []
        for p, s in zip(self.points, scores):
            fits = {k: 0.8 for k in [*score_calls.KEYS, (3, 4)]}
            if s in fits:
                fits[s] = 4.0
            out.append(dict(p, heard=fits))
        return out

    def test_called_scores_put_wrong_winners_right(self):
        truth = [p["near_won"] for p in self.points]
        rng = np.random.default_rng(3)
        wrong = rng.permutation(len(truth))[:len(truth) // 4]
        for i in wrong:
            self.points[i]["near_won"] = not truth[i]
        for p in self.points:
            p["sure"] = 0.75
        right = lambda rows: sum((f["near_won"] > 0.5) == t for f, t in zip(score_reader.read(rows)[0], truth))
        self.assertGreater(right(self.called(self.scores)), right(self.points))

    def test_it_tells_before_how_many_points_a_score_was_heard(self):
        called = self.called(self.scores)
        for p in called[::2]:                                    # half of them: nobody said anything
            p["heard"] = dict.fromkeys(p["heard"], 0.9)
        heard = [f["heard"] for f in score_reader.read(called)[0]]
        self.assertEqual(heard, [i % 2 == 1 and s != (0, 0) for i, s in enumerate(self.scores)])
        self.assertFalse(any(f["heard"] for f in score_reader.read(self.points)[0]))
        self.assertFalse(score_calls.clear(None))

    def test_scores_that_do_not_fit_the_match_are_left_out(self):
        mixed = [self.scores[i] for i in np.random.default_rng(1).permutation(len(self.scores))]
        found, plain = score_reader.read(self.called(mixed))[0], score_reader.read(self.points)[0]
        self.assertEqual([f["near_won"] for f in found], [f["near_won"] for f in plain])
        self.assertFalse(any(f["heard"] for f in found))


class WhisperTest(unittest.TestCase):
    def test_the_text_that_fits_is_told_whatever_the_others_are(self):
        torch.manual_seed(0)
        sizes = dict(n_vocab=51866, n_audio_ctx=1500, n_audio_state=16, n_audio_head=2, n_audio_layer=1, n_text_ctx=32, n_text_layer=1, n_mels=8)
        model = whisper_model.Whisper(sizes).eval()
        for p in model.parameters():
            torch.nn.init.normal_(p, std=0.1)
        model.pitches.fill_(0.01)
        sound = torch.randn(2, 16000)
        together, alone = whisper_model.fit(model, sound, score_calls.TEXTS[:4]), whisper_model.fit(model, sound, score_calls.TEXTS[1:2])
        self.assertEqual(together.shape, (2, 4))
        np.testing.assert_allclose(together[:, 1], alone[:, 0], rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
