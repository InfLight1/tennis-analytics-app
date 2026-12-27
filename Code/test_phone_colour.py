"""An iPhone's HDR video looks like the normal one to everything that reads its colours. Needs ffmpeg."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pandas as pd

import calibration
import motion_frames
import phone_colour
import player_appearance
import point_finder

# a court, a player and a ball, twice: in normal colour and as an iPhone would store them
SCENE = ("color=0x35608a:s=640x360:r=30:d=1,drawbox=100:100:60:120:0xc03030:fill,drawbox=400:200:12:12:0xd8e840:fill,"
         "drawbox=0:300:640:6:0xf0f0f0:fill")
TO_HDR = ("zscale=pin=bt709:tin=bt709:min=bt709:rin=tv:p=bt2020:t=arib-std-b67:m=bt2020nc:r=tv:npl=203,format=yuv420p10le")


def video(path, hdr):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", SCENE + ",format=yuv420p,scale=out_color_matrix=bt709:out_range=tv"
                    + ("," + TO_HDR if hdr else ""), "-c:v", "libx264", "-qp", "4", "-colorspace", "bt2020nc" if hdr else "bt709",
                    "-color_trc", "arib-std-b67" if hdr else "bt709", "-color_primaries", "bt2020" if hdr else "bt709", str(path)], check=True)
    return path


class HdrVideo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.plain, cls.hdr = (video(Path(cls.dir.name) / f"{n}.mp4", n == "hdr") for n in ("plain", "hdr"))

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_told_apart(self):
        self.assertTrue(phone_colour.is_hdr(self.hdr))
        self.assertFalse(phone_colour.is_hdr(self.plain))
        self.assertFalse(phone_colour.is_hdr(Path(self.dir.name) / "missing.mp4"))

    def ball_stands_out(self, video, hdr):
        grey = next(motion_frames.read_frames(cv2.VideoCapture(str(video)), None, 1, hdr))[1][:, :, 1].astype(float)
        return grey[204:208, 404:408].mean() - grey[170:190, 380:430].mean()

    def test_the_ball_stands_out_again(self):
        plain, flat, fixed = self.ball_stands_out(self.plain, False), self.ball_stands_out(self.hdr, False), self.ball_stands_out(self.hdr, True)
        self.assertLess(flat, 0.85 * plain)
        self.assertGreater(fixed, 0.88 * plain)

    def test_every_picture_looks_more_normal(self):
        plain = cv2.VideoCapture(str(self.plain)).read()[1].astype(float)
        off = {"as stored": cv2.VideoCapture(str(self.hdr)).read()[1], "court marking": calibration.extract_calibration_frame(self.hdr),
               "3D camera": point_finder._picture(self.hdr, 0.5)}
        small = Path(self.dir.name) / "small.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(self.hdr), "-vf", phone_colour.FILTER, "-pix_fmt", "yuv420p", str(small)], check=True)
        self.assertFalse(phone_colour.is_hdr(small))
        off["small copy"] = cv2.VideoCapture(str(small)).read()[1]
        off = {name: np.abs(picture - plain).mean() for name, picture in off.items()}
        for name in ("court marking", "3D camera", "small copy"):
            self.assertLess(off[name], 0.8 * off["as stored"], name)

    def test_outfits_keep_their_colour(self):
        people = pd.DataFrame([dict(frame=f, far=far, x1=100, y1=100, x2=160, y2=220) for f in range(8) for far in (False, True)])
        events = pd.DataFrame(dict(rally_id=[0, 0], frame=[0, 7]))
        shirts = [player_appearance._outfits(video, people, events)[0] for video in (self.plain, self.hdr)]
        with mock.patch.object(phone_colour, "is_hdr", return_value=False):
            flat = player_appearance._outfits(self.hdr, people, events)[0]
        self.assertLess(np.linalg.norm(shirts[1] - shirts[0]), 0.8 * np.linalg.norm(flat - shirts[0]))

    def test_normal_video_is_left_alone(self):
        raw = cv2.VideoCapture(str(self.plain)).read()[1]
        self.assertTrue((calibration.extract_calibration_frame(self.plain) == raw).all())


if __name__ == "__main__":
    unittest.main()
