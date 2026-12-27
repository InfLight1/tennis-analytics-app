"""Score an exam run with the pauses between points put back: python Training/score_with_pauses.py <vid> <run folder> [--marked-at F]

Match videos online have the time between points cut out, so points run into each other and the app merges some. A phone
recording keeps that time. This finds every cut, puts PAUSE_S of empty time there, runs the points engine again on the
saved ball and player boxes, and scores the result against the on-screen scoreboard. The pauses are empty (nobody walks
or picks up balls), so real recordings are a bit harder than this.
"""
import argparse
from collections import deque
import contextlib
import io
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "Code"), str(ROOT / "Training")]
import camera_steady  # noqa: E402
import config  # noqa: E402
import hit_sounds  # noqa: E402
import player_appearance  # noqa: E402
import point_finder  # noqa: E402
import rally_outcomes  # noqa: E402
import score_vs_scoreboard  # noqa: E402
import serve_formation  # noqa: E402

PAUSE_S = 10.0
WAIT_S = 2.0                    # clips cut right before the serve hide the players getting ready: hold them still this long
W, H, TOP = 480, 270, 70        # small gray pictures, without the strip that holds the scoreboard


def picture_change(video):
    """Per frame i: how much of the picture (per mille) changed over i-1 > i and over i-3 > i+2."""
    cmd = ["ffmpeg", "-loglevel", "error", "-i", str(video), "-an", "-vf", f"scale={W}:{H}:flags=area",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    apart = lambda a, b: float((np.abs(a - b) > 18).mean() * 1000)
    last, change = deque(maxlen=6), []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
        while len(b := p.stdout.read(W * H)) == W * H:
            last.append(np.frombuffer(b, np.uint8).reshape(H, W)[TOP:].astype(np.int16))
            if len(last) == 6:
                change.append((apart(last[2], last[3]), apart(last[0], last[5])))
    return np.pad(np.array(change).reshape(-1, 2), ((3, 2), (0, 0)))


def spikes(step, ratio, floor):
    """Frames that changed far more than the frames around them."""
    out = []
    for i in range(4, len(step) - 4):
        around = max(step[i - 3:i].max(), step[i + 1:i + 4].max(), 1.5)
        if step[i] > floor and step[i] > ratio * around:
            out.append(i)
    return out


def near_moved(players, court, i):
    """How far (cm) the near players moved between frame i-1 and i, NaN when there is nobody to compare."""
    if players.x1.isna().all():
        return np.nan
    d = serve_formation.court_positions(players, court)
    d = d[d.cx.between(-900, serve_formation.NET) & d.cy.between(-380, 1220)]
    before, after = (d.loc[d.frame == f, ["cx", "cy"]].to_numpy(float) for f in (i - 1, i))
    apart = np.abs(before[:, None] - after[None]).sum(axis=2)
    pairs = linear_sum_assignment(apart)
    return apart[pairs].mean() if len(pairs[0]) else np.nan


def doubles_cuts(change, players, court):
    """Frames where nearly the whole change of 5 frames comes at once, and it is far more than in any frame around it or the
    near players jump (with nobody near: where it comes far faster than usual, counting repeated pictures before it)."""
    step, over = change.T
    repeated = step < 0.12 * np.maximum(over, 3)
    run = np.zeros(len(step), int)                      # repeated pictures right before this one
    for i in range(1, len(step)):
        run[i] = run[i - 1] + 1 if repeated[i - 1] else 0
    speed = np.where(repeated, np.nan, step / (run + 1))
    in_frame = dict(tuple(players.groupby("frame")))
    found = []
    for i in range(12, len(step) - 12):
        if step[i] <= 5 or step[i] < step[i - 10:i + 11].max() or step[i] <= 0.75 * max(over[i], 1):
            continue
        if step[i] > 8 and step[i] > 3 * max(step[i - 10:i].max(), step[i + 1:i + 11].max()):
            found.append(i)
            continue
        around = np.r_[speed[i - 10:i], speed[i + 1:i + 11]]
        usual = max(np.nanpercentile(around, 75), 1) if np.isfinite(around).any() else 1
        moved = near_moved(pd.concat([in_frame.get(f, players[:0]) for f in (i - 1, i)]), court, i)
        if moved >= 90 or np.isnan(moved) and speed[i] > 3 * usual:
            found.append(i)
    return found


def find_cuts(change, players, court, doubles=False):
    """Singles: a strong picture spike, or a weak one where the players jump too. Doubles: see doubles_cuts."""
    step = change[:, 0]
    if doubles:
        found = doubles_cuts(change, players, court)
    else:
        jumps = serve_formation.cuts(serve_formation.tracks(players, court))
        weak = [c for c in spikes(step, 1.4, 4.0) if any(abs(c - j) <= 4 for j in jumps)]
        found = {*spikes(step, 2.5, 6.0), *weak}
    cuts = []
    for c in sorted(found):
        if not cuts or c - cuts[-1] > 20:
            cuts.append(c)
        elif step[c] > step[cuts[-1]]:                  # a swing just before the cut can look like one
            cuts[-1] = c
    return np.array(cuts, int)


def between_points(cuts, change, ends, fps):
    """The cuts, and one more wherever a point ended (ends: frames where the board changes) and none was found: in a real
    match the players rest there. In nearly all of these videos the board changes at the cut, within 0.25 s; in one it does
    not, and then nothing is added. The new cut is the most sudden change of the picture there."""
    step, over = change.T
    apart = np.array([np.abs(cuts - t).min(initial=np.inf) for t in ends]) / fps
    if np.median(apart) > 0.5:
        return cuts
    more = []
    for t in np.asarray(ends)[apart > 1]:
        near = np.arange(max(int(t - 0.5 * fps), 0), min(int(t + 0.5 * fps), len(step)))
        sudden = near[step[near] > 0.75 * over[near]]
        if len(sudden):
            more.append(sudden[step[sudden].argmax()])
    return np.sort(np.r_[cuts, np.array(more, int)])


class PausedSound(hit_sounds.Sound):
    """The video's sound for frames on the longer clock."""
    def __init__(self, video, later, fps):
        super().__init__(video)
        self.filmed = np.full(later[-1] + 1, np.nan)
        self.filmed[later] = np.arange(len(later)) / fps

    def evidence(self, events, cam, seconds):
        filmed = np.full(len(seconds), np.nan)
        n = min(len(seconds), len(self.filmed))
        filmed[:n] = self.filmed[:n]
        return super().evidence(events, cam, filmed)


def waiting(players, starts, fps):
    """Player boxes with everyone standing still for WAIT_S before each clip (starts: its first frame, on the longer clock)."""
    held = []
    for c in starts:
        first = players[(players.frame >= c) & (players.frame < c + 5)]
        if len(first):
            first = first[first.frame == first.groupby("frame").size().idxmax()]      # the tracker needs a frame or two after a cut
            held += [first.assign(frame=c - k) for k in range(1, int(WAIT_S * fps) + 1) if c - k >= 0]
    return pd.concat([players, *held], ignore_index=True).sort_values("frame", kind="stable").reset_index(drop=True)


def end_swaps(video, boxes, steadied, court, events):
    """{rally: swapped} by the outfits, as the app does it. events: in the video's own frames, like the boxes."""
    feet = np.c_[(steadied.x1 + steadied.x2) / 2, steadied.y2].astype(float)[:, None]
    ground = cv2.perspectiveTransform(feet, court)[:, 0]
    boxes, steadied = (d.assign(type="player") for d in (boxes, steadied))
    return player_appearance.rally_end_swaps(video, boxes.assign(table_x=ground[:, 0], table_y=ground[:, 1]), events,
                                             player_appearance.people_on_court(steadied, court))


def ends_right(vid, out, after_point, fps):
    """(rallies with a winner that have the players at the right ends, all of them); right = as in the first of them."""
    truth = pd.read_csv(ROOT / "Training" / "score_truth" / f"{vid}.csv")
    near = score_vs_scoreboard.sides(truth, score_vs_scoreboard.NEAR_AT_START[vid])
    called = out[out.winner.isin(["near", "far"])].sort_values("start_frame")
    at = np.searchsorted(truth.time_s.to_numpy(float) * fps, (called.start_frame + called.end_frame) / 2)
    swaps = called.swapped if "swapped" in out else [False] * len(called)      # without it nobody changes ends (scoring.by_player)
    pairs = [(near[k], swapped) for k, swapped in zip(at, swaps) if after_point <= k < len(near)]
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
    fps, seconds = camera_steady.probe(video)
    marked_s = a.marked_at * seconds
    score_vs_scoreboard.APP_FPS = fps
    path = camera_steady.load_path(folder / "camera_path.json")
    boxes = pd.read_csv(folder / "raw_players_1080p.csv").dropna().reset_index(drop=True)
    balls, people = (camera_steady.steady(d, *path, fps, 1920, 1080) for d in (pd.read_csv(a.run / "raw_ball.csv"), boxes))
    steadied = people
    truth = pd.read_csv(ROOT / "Training" / "score_truth" / f"{a.vid}.csv")
    if a.until_point:
        end = truth.time_s[truth.point == a.until_point].iloc[0] * fps + 1
        balls, people = (d[d.frame <= end] for d in (balls, people))
    court = np.load(folder / "image_to_court_1080p.npy")
    cam = point_finder.fit_camera(court, point_finder._picture(video, marked_s), people[(people.frame - marked_s * fps).abs() <= 1])

    change = picture_change(video)
    cuts = between_points(find_cuts(change, people, court, a.doubles), change, truth.time_s * fps, fps)
    later = np.arange(len(change)) + int(PAUSE_S * fps) * np.searchsorted(cuts, np.arange(len(change)), side="right")
    balls, people = (d[d.frame < len(later)].assign(frame=lambda d: later[d.frame.to_numpy(int)]) for d in (balls, people))
    if a.waiting:
        people = waiting(people, later[np.r_[0, cuts]], fps)
    with contextlib.redirect_stdout(io.StringIO()):
        events = point_finder.find_events(balls, people, court, 1920, cam, fps, a.workers, a.doubles, PausedSound(video, later, fps))
    unpaused = lambda frames: np.searchsorted(later, frames, side="right") - 1       # back to the video's own frames
    filmed = events.assign(frame=unpaused(events.frame))
    filmed.to_csv(a.run / "events_with_pauses.csv", index=False)                    # for train_hit_sounds.py
    swaps = end_swaps(video, boxes, steadied, court, filmed)
    out = rally_outcomes.rally_outcomes(events, fps, swaps)
    for k in ("start_frame", "end_frame"):                  # where the scoreboard was read
        out[k] = unpaused(out[k])
    print(f"{len(cuts)} cuts, {PAUSE_S:.0f} s put back at each{', players held still before it' if a.waiting else ''}")
    df = score_vs_scoreboard.evaluate(a.vid, events, out)
    df = df[df.point.between(a.after_point + 1, a.until_point or df.point.max())]
    df.to_csv(a.run / "points_with_pauses.csv", index=False)
    score_vs_scoreboard.report(a.vid, df)
    print("  right ends  %d/%d" % ends_right(a.vid, out, a.after_point, fps))


if __name__ == "__main__":
    main()
