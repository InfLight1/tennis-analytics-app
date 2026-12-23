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

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "Code"), str(ROOT / "Training")]
import camera_steady  # noqa: E402
import config  # noqa: E402
import player_appearance  # noqa: E402
import point_finder  # noqa: E402
import rally_outcomes  # noqa: E402
import score_vs_scoreboard  # noqa: E402
import serve_formation  # noqa: E402

FPS = 30
PAUSE_S = 10.0
WAIT_S = 2.0                    # clips cut right before the serve hide the players getting ready: hold them still this long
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


def waiting(players, starts):
    """Player boxes with everyone standing still for WAIT_S before each clip (starts: its first frame, on the longer clock)."""
    held = []
    for c in starts:
        first = players[(players.frame >= c) & (players.frame < c + 3)]
        if len(first):
            first = first[first.frame == first.frame.min()]
            held += [first.assign(frame=c - k) for k in range(1, int(WAIT_S * FPS) + 1) if c - k >= 0]
    return pd.concat([players, *held], ignore_index=True).sort_values("frame", kind="stable").reset_index(drop=True)


def end_swaps(video, boxes, steadied, court, events):
    """{rally: swapped} by the outfits, as the app does it. events: in the video's own frames, like the boxes."""
    feet = np.c_[(steadied.x1 + steadied.x2) / 2, steadied.y2].astype(float)[:, None]
    ground = cv2.perspectiveTransform(feet, court)[:, 0]
    boxes, steadied = (d.assign(type="player") for d in (boxes, steadied))
    return player_appearance.rally_end_swaps(video, boxes.assign(table_x=ground[:, 0], table_y=ground[:, 1]), events,
                                             player_appearance.people_on_court(steadied, court), FPS)


def ends_right(vid, out, swaps, after_point):
    """(rallies with a winner that have the players at the right ends, all of them); right = as in the first of them."""
    truth = pd.read_csv(ROOT / "Training" / "score_truth" / f"{vid}.csv")
    near = score_vs_scoreboard.sides(truth, score_vs_scoreboard.NEAR_AT_START[vid])
    called = out[out.winner.isin(["near", "far"])].sort_values("start_frame")
    at = np.searchsorted(truth.time_s.to_numpy(float) * FPS, (called.start_frame + called.end_frame) / 2)
    pairs = [(near[k], swaps[int(r)]) for k, r in zip(at, called.rally_id) if after_point <= k < len(near)]
    return sum((n == pairs[0][0]) == (s == pairs[0][1]) for n, s in pairs), len(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vid")
    ap.add_argument("run", type=Path)
    ap.add_argument("--marked-at", type=float, default=0.42, help="the same value as in run_exam_match.py")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--doubles", action="store_true")
    ap.add_argument("--after-point", type=int, default=0, help="score only the points after this one (a held-back part)")
    ap.add_argument("--until-point", type=int, help="look at and score only the points up to this one (the other part is held back)")
    ap.add_argument("--waiting", action="store_true", help=f"hold the players still for {WAIT_S:.0f} s before each clip (see WAIT_S)")
    a = ap.parse_args()
    config.MATCH_TYPE = "doubles" if a.doubles else "singles"
    folder = a.run.resolve().parent
    video = folder / "video_30fps_1080p.mp4"
    marked_s = a.marked_at * camera_steady.probe(video)[1]
    path = camera_steady.load_path(folder / "camera_path.json")
    boxes = pd.read_csv(folder / "raw_players_1080p.csv").dropna().reset_index(drop=True)
    balls, people = (camera_steady.steady(d, *path, FPS, 1920, 1080) for d in (pd.read_csv(a.run / "raw_ball.csv"), boxes))
    steadied = people
    if a.until_point:
        truth = pd.read_csv(ROOT / "Training" / "score_truth" / f"{a.vid}.csv")
        end = truth.time_s[truth.point == a.until_point].iloc[0] * FPS + 1
        balls, people = (d[d.frame <= end] for d in (balls, people))
    court = np.load(folder / "image_to_court_1080p.npy")
    cam = point_finder.fit_camera(court, point_finder._picture(video, marked_s), people[(people.frame - marked_s * FPS).abs() <= 1])

    change = picture_change(video)
    cuts = find_cuts(change, people, court, a.doubles)
    later = np.arange(len(change)) + int(PAUSE_S * FPS) * np.searchsorted(cuts, np.arange(len(change)), side="right")
    balls, people = (d[d.frame < len(later)].assign(frame=lambda d: later[d.frame.to_numpy(int)]) for d in (balls, people))
    if a.waiting:
        people = waiting(people, later[np.r_[0, cuts]])
    with contextlib.redirect_stdout(io.StringIO()):
        events = point_finder.find_events(balls, people, court, 1920, cam, FPS, a.workers, doubles=a.doubles)
    unpaused = lambda frames: np.searchsorted(later, frames, side="right") - 1       # back to the video's own frames
    swaps = end_swaps(video, boxes, steadied, court, events.assign(frame=unpaused(events.frame)))
    out = rally_outcomes.rally_outcomes(events, FPS, swaps)
    for k in ("start_frame", "end_frame"):                  # where the scoreboard was read
        out[k] = unpaused(out[k])
    print(f"{len(cuts)} cuts, {PAUSE_S:.0f} s put back at each{', players held still before it' if a.waiting else ''}")
    df = score_vs_scoreboard.evaluate(a.vid, events, out)
    df = df[df.point.between(a.after_point + 1, a.until_point or df.point.max())]
    df.to_csv(a.run / "points_with_pauses.csv", index=False)
    score_vs_scoreboard.report(a.vid, df)
    if swaps:
        print("  right ends  %d/%d" % ends_right(a.vid, out, swaps, a.after_point))


if __name__ == "__main__":
    main()
