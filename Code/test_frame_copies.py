import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import frame_copies


def kept(rate, box="mkv", video_filter=None, times=None, extra=()):
    """Which pictures of a numbered video (brightness = number mod 60) are left after thinning to 30 fps, and when the new
    video starts, the old one's start taken off. times: ffmpeg expression for the picture times."""
    with tempfile.TemporaryDirectory() as d:
        src, new = Path(d) / f"in.{box}", Path(d) / "out.mkv"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=black:s=32x32:r={rate}:d=6,format=gray,geq=lum='4*mod(N,60)'"
                        + (f",setpts={times}" if times else ""), "-fps_mode", "passthrough", "-c:v", "ffv1", *extra, str(src)], check=True)
        was = frame_copies.picture_times(src)
        film = frame_copies.frame_rate(was)
        video_filter = video_filter or frame_copies.even_thinning(film, 30, min(was))[0]
        subprocess.run(["ffmpeg", "-v", "error", "-copyts", "-i", str(src), "-vf", video_filter, "-c:v", "ffv1", str(new)], check=True)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(new), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                             capture_output=True, check=True).stdout
        moved = min(frame_copies.picture_times(new)) - min(was)
    return film, np.diff(np.frombuffer(raw, np.uint8).reshape(-1, 32 * 32)[:, 0].astype(int) // 4) % 60, moved


class KeepEvenlySpacedPictures(unittest.TestCase):
    def test_60_fps_keeps_every_second_picture(self):
        for rate in ("60", "60000/1001"):
            film, steps, _ = kept(rate)                         # mkv rounds picture times to the millisecond
            self.assertEqual(str(film), rate)
            self.assertGreater(len(steps), 170)
            self.assertEqual(set(steps), {2}, rate)

    def test_the_plain_filter_does_not(self):
        self.assertEqual(set(kept("60", video_filter="fps=30")[1]), {1, 2, 3})

    def test_a_video_that_starts_late(self):
        """Phones save the first picture a little after the sound. It must not land on the edge again, nor move the sound."""
        for late in (0.0083, 0.0085, 0.4):
            film, steps, moved = kept("60000/1001", "mov", times=f"PTS+{late}/TB", extra=("-video_track_timescale", "600"))
            self.assertEqual((str(film), set(steps)), ("60000/1001", {2}), late)
            self.assertLess(abs(moved), 0.026)

    def test_a_phone_that_goes_from_30_to_60_pictures_a_second(self):
        steps = kept("60", times="'round(if(lt(N,60),2*N,N+60)/60/TB)'")[1]
        self.assertEqual((set(steps[:55]), set(steps[65:])), ({1}, {2}))

    def test_other_rates(self):
        self.assertEqual(set(kept("120")[1]), {4})
        self.assertEqual(set(kept("50")[1]), {2})        # 25 fps, evenly: better than 30 with jumps

    def test_a_phone_that_films_slower_in_the_dark(self):
        with tempfile.TemporaryDirectory() as d:
            src, new = Path(d) / "in.mp4", Path(d) / "new.mp4"

            def film(times, seconds):
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=s=64x36:r=30:d={seconds}", "-vf",
                                f"setpts={times}", "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "ultrafast", "-bf", "2",
                                "-video_track_timescale", "600", str(src)], check=True)
            def loses_time(video, fps=30):
                return frame_copies.loses_time(frame_copies.picture_times(video), fps)

            film("PTS", 100)
            self.assertFalse(loses_time(src))
            film("'if(lt(N,1500),N/30,50+(N-1500)/24)/TB'", 100)                    # 30 pictures a second, then 24
            self.assertTrue(loses_time(src))
            subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-vf", frame_copies.even_thinning(30, 30)[0], str(new)], check=True)
            self.assertFalse(loses_time(new))
            self.assertAlmostEqual(frame_copies.picture_times(new)[-1], 112.5, delta=0.2)
            film("'(N+3*gte(N,1000))/30/TB'", 100)                                  # three pictures lost at once
            self.assertTrue(loses_time(src))
            film("'(N+gte(N,900)+gte(N,1800)+gte(N,2700))/30/TB'", 100)             # one now and then
            self.assertTrue(loses_time(src))
            self.assertFalse(frame_copies.loses_time([], 30))

    def test_the_app_puts_an_evening_video_on_an_even_clock_once(self):
        import dev_server
        app = dev_server.modal_app
        with tempfile.TemporaryDirectory() as d, mock.patch.object(app, "JOBS_DIR", d):
            for job, times in (("dusk", "if(lt(N,90),N,1.25*N-22.5)"), ("day", "N")):      # 30 pictures a second, then 24
                video = Path(app._job_paths(job)["video_path"])
                video.parent.mkdir(parents=True)
                subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x36:r=30:d=6", "-vf",
                                f"settb=1/3000,setpts='round(100*({times}))'", "-fps_mode", "passthrough", "-enc_time_base", "1/3000",
                                "-c:v", "libx264", str(video)], check=True)
                uploaded, tries = video.read_bytes(), []
                for _ in range(2):                    # tried again: the filled gaps must not be taken for copies
                    self.assertAlmostEqual(app.to_pipeline_fps_remote.local(job), 30, delta=0.1)
                    tries.append(video.read_bytes())
                self.assertEqual(tries[0] != uploaded, job == "dusk")
                self.assertEqual(*tries)

    def test_a_60_fps_video_trimmed_on_the_phone_keeps_its_start(self):
        """Trimming keeps the pictures back to the last key picture in the file, hidden: they must not shift the rest."""
        import dev_server
        app = dev_server.modal_app
        with tempfile.TemporaryDirectory() as d, mock.patch.object(app, "JOBS_DIR", d):
            full, video = Path(d) / "full.mp4", Path(app._job_paths("trim")["video_path"])
            video.parent.mkdir(parents=True)
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x36:r=60:d=12,format=gray,geq=lum='if(gte(T,9),255,0)'",
                            "-c:v", "libx264", "-g", "120", "-pix_fmt", "yuv420p", str(full)], check=True)
            subprocess.run(["ffmpeg", "-v", "error", "-ss", "5.5", "-i", str(full), "-c", "copy", str(video)], check=True)   # a key picture every 2 s
            app.to_pipeline_fps_remote.local("trim")
            cap, dark = cv2.VideoCapture(str(video)), 0
            while cap.read()[1].mean() < 128:
                dark += 1
            cap.release()
            self.assertAlmostEqual(dark / 30, 9 - 5.5, delta=0.05)

    def test_rate_with_dropped_pictures(self):
        t = np.delete(np.arange(600) / 60, [50, 51, 200, 333])
        self.assertEqual(frame_copies.frame_rate(np.floor(t * 1000) / 1000), 60)
        self.assertIsNone(frame_copies.frame_rate([0, 1]))


if __name__ == "__main__":
    unittest.main()
