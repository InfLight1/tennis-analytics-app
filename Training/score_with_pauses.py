"""Score an exam run with the pauses between points put back: python Training/score_with_pauses.py <vid> <run folder> [--marked-at F]

Match videos online have the time between points cut out, so points run into each other and the app merges some. A phone
recording keeps that time. This finds every cut, puts PAUSE_S of empty time there, runs the points engine again on the
saved ball and player boxes, and scores the result against the on-screen scoreboard. The pauses are empty (nobody walks
or picks up balls), so real recordings are a bit harder than this.
"""
import argparse
import contextlib
import io
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "Code"), str(ROOT / "Training")]
import camera_steady  # noqa: E402
import point_finder  # noqa: E402
import rally_outcomes  # noqa: E402
import score_vs_scoreboard  # noqa: E402
import serve_formation  # noqa: E402

FPS = 30
PAUSE_S = 10.0
W, H, TOP = 480, 270, 70        # small gray pictures, without the strip that holds the scoreboard


def picture_change(video):
    """Per frame: how much of the picture changed since the frame before (per mille)."""
    cmd = ["ffmpeg", "-loglevel", "error", "-i", str(video), "-an", "-vf", f"scale={W}:{H}:flags=area",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    change, before = [0.0], None
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
        while len(b := p.stdout.read(W * H)) == W * H:
            g = np.frombuffer(b, np.uint8).reshape(H, W)[TOP:].astype(np.int16)
            if before is not None:
                change.append(float((np.abs(g - before) > 18).mean() * 1000))
            before = g
    return np.array(change)


def spikes(change, ratio, floor):
    """Frames that changed far more than the frames around them."""
    out = []
    for i in range(4, len(change) - 4):
        around = max(change[i - 3:i].max(), change[i + 1:i + 4].max(), 1.5)
        if change[i] > floor and change[i] > ratio * around:
            out.append(i)
    return out


def find_cuts(change, players, court, doubles=False):
    """A strong picture spike, or a weak one where the players jump too. Doubles: spikes only, no single player to follow."""
    if doubles:
        found = spikes(change, 2.0, 5.0)
    else:
        jumps = serve_formation.cuts(serve_formation.tracks(players, court))
        weak = [c for c in spikes(change, 1.4, 4.0) if any(abs(c - j) <= 4 for j in jumps)]
        found = {*spikes(change, 2.5, 6.0), *weak}
    cuts = []
    for c in sorted(found):
        if not cuts or c - cuts[-1] > 20:
            cuts.append(c)
    return np.array(cuts, int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vid")
    ap.add_argument("run", type=Path)
    ap.add_argument("--marked-at", type=float, default=0.42, help="the same value as in run_exam_match.py")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--doubles", action="store_true")
    ap.add_argument("--after-point", type=int, default=0, help="score only the points after this one (a held-back part)")
    a = ap.parse_args()
    folder = a.run.resolve().parent
    video = folder / "video_30fps_1080p.mp4"
    marked_s = a.marked_at * camera_steady.probe(video)[1]
    path = camera_steady.load_path(folder / "camera_path.json")
    balls, people = (camera_steady.steady(pd.read_csv(f), *path, FPS, 1920, 1080)
                     for f in (a.run / "raw_ball.csv", folder / "raw_players_1080p.csv"))
    court = np.load(folder / "image_to_court_1080p.npy")
    cam = point_finder.fit_camera(court, point_finder._picture(video, marked_s), people[(people.frame - marked_s * FPS).abs() <= 1])

    change = picture_change(video)
    cuts = find_cuts(change, people, court, a.doubles)
    later = np.arange(len(change)) + int(PAUSE_S * FPS) * np.searchsorted(cuts, np.arange(len(change)), side="right")
    balls, people = (d[d.frame < len(later)].assign(frame=lambda d: later[d.frame.to_numpy(int)]) for d in (balls, people))
    with contextlib.redirect_stdout(io.StringIO()):
        events = point_finder.find_events(balls, people, court, 1920, cam, FPS, a.workers, doubles=a.doubles)
    out = rally_outcomes.rally_outcomes(events, fps=FPS)
    for k in ("start_frame", "end_frame"):                  # back to the video's own frames, where the scoreboard was read
        out[k] = np.searchsorted(later, out[k], side="right") - 1
    print(f"{len(cuts)} cuts, {PAUSE_S:.0f} s put back at each")
    df = score_vs_scoreboard.evaluate(a.vid, events, out)
    score_vs_scoreboard.report(a.vid, df[df.point > a.after_point])


if __name__ == "__main__":
    main()
