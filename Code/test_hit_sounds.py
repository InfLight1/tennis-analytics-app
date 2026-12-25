"""What the sound says about hits and bounces. Run: python test_hit_sounds.py"""
from pathlib import Path
import subprocess
import tempfile
import types
import unittest
import wave

import numpy as np
import pandas as pd

import hit_sounds
from hit_sounds import RATE

FPS, SECONDS, LATE = 30, 200, 0.12
CAM = types.SimpleNamespace(pos=np.array([-600.0, 411.0, 250.0]))
KINDS = {"near": (0.0, 3000, 0.5), "bounce": (1700.0, 700, 0.12), "far": (2377.0, 2200, 0.2)}      # where, Hz, how loud


def rallies():
    """Every 10 s a rally: near hit, bounce, far hit, bounce, and again."""
    rows = []
    for rally in range(SECONDS // 10 - 1):
        for k in range(8):
            kind = ("near", "bounce", "far", "bounce")[k % 4]
            rows.append(dict(rally_id=rally, frame=60 + rally * 300 + k * 21, event_type="bounce" if kind == "bounce" else "hit",
                             player_side="" if kind == "bounce" else kind, table_x=KINDS[kind][0], table_y=400.0, estimated=False))
    return pd.DataFrame(rows)


def film(path, events, late=LATE, loud=1.0):
    """A sound file in which every event is a short burst that reaches the phone after its way through the air."""
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.004, RATE * SECONDS)
    for e in events.itertuples():
        where, pitch, volume = KINDS[e.player_side or "bounce"]
        height = 100.0 if e.event_type == "hit" else 3.3
        at = int((e.frame / FPS + late + hit_sounds.distance(CAM, where, height, 400.0) / hit_sounds.SPEED) * RATE)
        t = np.arange(int(0.05 * RATE)) / RATE
        x[at:at + len(t)] += loud * volume * np.sin(2 * np.pi * pitch * t) * np.exp(-t * 120) + loud * volume * rng.normal(0, 0.3, len(t)) * np.exp(-t * 200)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((np.clip(x, -1, 1) * 32000).astype(np.int16).tobytes())


class HitSounds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.path = Path(cls.folder.name) / "match.wav"
        cls.events = rallies()
        film(cls.path, cls.events)
        cls.seconds = np.arange(SECONDS * FPS) / FPS

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_the_delay_of_the_sound_is_found(self):
        _, _, _, late = hit_sounds.Sound(self.path).examples(self.events, CAM, self.seconds)
        self.assertLess(abs(late - LATE), 0.03)

    def test_a_hit_the_picture_missed_is_heard(self):
        missed = self.events.index[(self.events.event_type == "hit") & (self.events.index % 5 == 0)]
        heard = hit_sounds.Sound(self.path).evidence(self.events.drop(missed), CAM, self.seconds)
        frames, side = self.events.frame[missed].to_numpy(), np.where(self.events.player_side[missed] == "near", 0, 1)
        self.assertGreater(np.median(heard[frames, side]), 1.5)
        self.assertLess(np.median(heard[frames + 10, side]), -0.5)                # nothing a third of a second later
        self.assertGreater((heard[frames, side] > heard[frames, 1 - side]).mean(), 0.8)      # and from the right end

    def test_frames_that_were_never_filmed_say_nothing(self):
        seconds = self.seconds.copy()
        seconds[500:700] = np.nan
        heard = hit_sounds.Sound(self.path).evidence(self.events[~self.events.frame.between(480, 720)], CAM, seconds)
        self.assertTrue((heard[500:700] == 0).all())

    def test_no_sound_or_too_few_hits_give_no_evidence(self):
        silent = Path(self.folder.name) / "silent.wav"
        with wave.open(str(silent), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes(bytes(2 * RATE * SECONDS))
        self.assertIsNone(hit_sounds.Sound(silent).evidence(self.events, CAM, self.seconds))
        self.assertFalse(hit_sounds.Sound(Path(self.folder.name) / "no_such_file.mp4").usable)
        self.assertIsNone(hit_sounds.Sound(self.path).evidence(self.events[:20], CAM, self.seconds))

    def test_a_short_video_is_heard(self):
        part = self.events[self.events.frame < 100 * FPS]
        heard = hit_sounds.Sound(self.path).evidence(part, CAM, self.seconds[:100 * FPS])
        near = part.frame[part.player_side == "near"]
        self.assertGreater(np.median(heard[near, 0]), 1.5)

    def test_sound_that_does_not_fit_the_picture_is_left_out(self):
        elsewhere = self.events.assign(frame=60 + self.events.rally_id * 300 + np.random.default_rng(3).integers(0, 200, len(self.events)))
        self.assertIsNone(hit_sounds.Sound(self.path).evidence(elsewhere, CAM, self.seconds))

    def test_nothing_is_heard_after_the_sound_breaks_off(self):
        cut = Path(self.folder.name) / "cut.wav"
        with wave.open(str(self.path)) as a, wave.open(str(cut), "wb") as b:
            b.setparams(a.getparams())
            b.writeframes(a.readframes(RATE * 150))
        heard = hit_sounds.Sound(cut).evidence(self.events[self.events.frame < 145 * FPS], CAM, self.seconds)
        self.assertTrue((heard[150 * FPS:] == 0).all())
        self.assertTrue((heard[60 * FPS:140 * FPS] != 0).any())

    def test_sound_that_starts_late_keeps_its_time(self):
        late = Path(self.folder.name) / "late.mkv"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=64x36:r=10:d=8", "-itsoffset", "3",
                        "-f", "lavfi", "-i", "sine=1000:d=5", "-c:a", "pcm_s16le", str(late)], check=True)
        loud = hit_sounds.loudness(late).max(1)
        self.assertAlmostEqual(np.argmax(loud > loud.max() - 5) / hit_sounds.STEPS, 3.0, delta=0.05)

    def test_learning_tells_kinds_apart_and_stays_near_home(self):
        rng = np.random.default_rng(0)
        kind = rng.integers(0, 4, 800)
        x = rng.normal(0, 1, (800, 12)) + 3 * np.eye(12)[kind]
        start = hit_sounds.new_net(x, rng)
        net = hit_sounds.learn(start, x, kind, rng, epochs=40, rate=3e-3)
        self.assertGreater((hit_sounds.opinion([net], x).argmax(1) == kind).mean(), 0.93)
        held = hit_sounds.learn(start, x, kind, rng, epochs=40, rate=3e-3, home=1.0)
        self.assertLess(np.abs(held[2] - start[2]).mean(), np.abs(net[2] - start[2]).mean() / 2)


if __name__ == "__main__":
    unittest.main()
