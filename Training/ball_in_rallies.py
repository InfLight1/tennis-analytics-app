"""Where the app has the ball during rallies, on the hand-checked pictures of the exam matches (score totals only).

The app follows whole flights, so the ball has a place in every frame of a rally it found, seen or not. Right = within the
tolerance grade_auto_label.matches uses. Pictures outside the rallies the app found (a ball bounced before a serve,
rolling away, or a missed rally) are counted, not judged. A rest is put back at every cut, for doubles with the players
held still before the clip, as score_with_pauses.py --waiting does.

Usage: python Training/ball_in_rallies.py <vid> [...] [--run m3_1080] [--workers 6]
Run each match first: python Training/run_exam_match.py <vid> --weights <ball model> --tag m3_1080 --motion --camera --height 1080
"""
import argparse, contextlib, io
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd

import score_with_pauses as pauses             # noqa: E402  (puts Code/ on the path)
import ball_flight                             # noqa: E402
import camera_steady                           # noqa: E402
import config                                  # noqa: E402
import frame_timing                            # noqa: E402
import point_finder                            # noqa: E402
from compare_models import load_exam, video_of  # noqa: E402
from grade_auto_label import matches           # noqa: E402
from run_exam_match import DOUBLES             # noqa: E402

MARKED_AT = 0.42                               # run_exam_match.py's default
REST_S = 10.0                                  # put back at every cut


def place(rallies, when, fps):
    """(is `when` in a rally, court position of the ball then or None). when: frame on the engine's clock."""
    for flights in rallies:
        if flights[0]["fa"] <= when <= flights[-1]["fb"]:
            for s in flights:
                if s["fa"] <= when <= s["fb"]:
                    span = s["fb"] - s["fa"]
                    u, t = (when - s["fa"]) / span, span / fps          # a cubic through both ends and their speeds
                    return True, ((2 * u**3 - 3 * u**2 + 1) * s["p0"] + (u**3 - 2 * u**2 + u) * t * s["v0"]
                                  + (-2 * u**3 + 3 * u**2) * s["p1"] + (u**3 - u**2) * t * s["v1"])
            return True, None
    return False, None


def follow(vid, run, workers):
    """The rallies' flights, when each picture was taken on the engine's clock, the camera, the camera's path and the frame rate."""
    config.MATCH_TYPE = "doubles" if vid in DOUBLES else "singles"
    folder = pauses.ROOT / "Training" / "exam_runs" / vid
    size = "_1080p" if (folder / "image_to_court_1080p.npy").exists() else ""
    video = next((p for p in (folder / f"video_30fps{size}.mp4", folder / "video_30fps.mp4") if p.exists()), video_of(vid))
    fps, seconds = camera_steady.probe(video)
    path = camera_steady.load_path(folder / "camera_path.json")
    boxes = pd.read_csv(folder / f"raw_players{size}.csv").dropna().reset_index(drop=True)
    balls, people = (camera_steady.steady(d, *path, fps, 1920, 1080) for d in (pd.read_csv(folder / run / "raw_ball.csv"), boxes))
    court = np.load(folder / f"image_to_court{size}.npy")
    cam = point_finder.find_camera(video, court, people, fps, path, MARKED_AT * seconds)

    change = pauses.picture_change(video)
    cuts = pauses.find_cuts(change, people, court, vid in DOUBLES)
    later = np.arange(len(change)) + int(REST_S * fps) * np.searchsorted(cuts, np.arange(len(change)), side="right")
    balls, people = (d[d.frame < len(later)].assign(frame=lambda d: later[d.frame.to_numpy(int)]) for d in (balls, people))
    if vid in DOUBLES:
        people = pauses.waiting(people, later[np.r_[0, cuts]], fps)
    late, measure = [], frame_timing.lateness
    with (patch.object(ball_flight, "to_rows", wraps=ball_flight.to_rows) as finished,
          patch.object(frame_timing, "lateness", lambda *a: late.append(measure(*a)) or late[-1]),
          contextlib.redirect_stdout(io.StringIO())):
        point_finder.find_events(balls, people, court, 1920, cam, fps, workers, vid in DOUBLES, pauses.PausedSound(video, later, fps))
    when = later + np.interp(later, np.arange(len(late[-1])), late[-1])       # the flights run on each picture's true time
    return finished.call_args.args[0], when, cam, path, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vids", nargs="+")
    ap.add_argument("--run", default="m3_1080")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    checked = load_exam()
    for vid in a.vids:
        rallies, when, cam, path, fps = follow(vid, a.run, a.workers)
        source_fps = cv2.VideoCapture(video_of(vid)).get(cv2.CAP_PROP_FPS)
        outside = right = wrong = 0
        for (v, frame), balls in checked.items():
            if v != vid or not balls:
                continue
            at = frame * fps / source_fps
            i = min(round(at), len(when) - 1)
            playing, spot = place(rallies, when[i] + at - i, fps)
            if not playing:
                outside += 1
                continue
            ok = False
            if spot is not None:
                x, y = cam.project(spot[None])[0][0] * 1920 / point_finder.WIDTH
                filmed = pd.DataFrame([dict(frame=i, pixel_x=x, pixel_y=y, x1=x, y1=y, x2=x, y2=y)])
                filmed = camera_steady.steady(filmed, *path, fps, 1920, 1080, undo=True).iloc[0]
                ok = any(matches(filmed.pixel_x, filmed.pixel_y, b) for b in balls)
            right, wrong = right + ok, wrong + (not ok)
        print(f"{vid}: ball in the right place in {right} of {right + wrong} pictures during rallies "
              f"({100 * right / max(right + wrong, 1):.0f}%), {outside} more with a ball outside them", flush=True)


if __name__ == "__main__":
    main()
