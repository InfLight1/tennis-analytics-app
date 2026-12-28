import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

import motion_frames


class Video:
    """Ten 4x4 pictures, each filled with its own number."""

    def __init__(self, at=0):
        self.at = at

    def read(self):
        if self.at >= 10:
            return False, None
        self.at += 1
        return True, np.full((4, 4, 3), self.at - 1, np.uint8)


def moments(frames):
    return [tuple(int(v) for v in seen[0, 0]) for _, seen in frames]


class MotionFrames(unittest.TestCase):
    def test_before_now_after(self):
        seen = moments(motion_frames.read_frames(Video(), None, 1))
        self.assertEqual(seen[0], (0, 0, 1))
        self.assertEqual(seen[4], (3, 4, 5))
        self.assertEqual(seen[9], (8, 9, 9))

    def test_a_chunk_that_starts_one_frame_early_matches_the_whole_video(self):
        whole = moments(motion_frames.read_frames(Video(), None, 1))
        self.assertEqual(moments(motion_frames.read_frames(Video(4), None, 1))[1:], whole[5:])

    def test_reading_ahead_changes_nothing(self):
        self.assertEqual(moments(motion_frames.read_ahead(motion_frames.read_frames(Video(), None, 1), 2)),
                         moments(motion_frames.read_frames(Video(), None, 1)))

    def test_reading_ahead_can_stop_early_and_reports_errors(self):
        ahead = motion_frames.read_ahead(iter(range(100)), 2)
        self.assertEqual(next(ahead), 0)
        ahead.close()

        def broken():
            yield 1
            raise OSError("video ended badly")
        with self.assertRaises(OSError):
            list(motion_frames.read_ahead(broken()))

    def test_a_program_that_fails_while_reading_ahead_still_ends(self):
        code = ("import itertools, motion_frames; ahead = motion_frames.read_ahead(itertools.count()); next(ahead); "
                "raise MemoryError")
        self.assertEqual(subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parent, capture_output=True,
                                        timeout=30).returncode, 1)

    def test_groups_keep_every_picture_in_order(self):
        self.assertEqual(list(motion_frames.in_groups(range(7), 3)), [[0, 1, 2], [3, 4, 5], [6]])

    def test_only_motion_weights_read_motion(self):
        self.assertTrue(motion_frames.reads_motion("/data/models/tennis_ball_motion.pt"))
        self.assertFalse(motion_frames.reads_motion("/data/models/tennis_ball_best.pt"))


if __name__ == "__main__":
    unittest.main()
