"""Score an exam run with the pauses between points put back: python Training/score_with_pauses.py <vid> <run folder> [--marked-at F]

Match videos online have the time between points cut out, so points run into each other and the app merges some. A phone
recording keeps that time. This finds every cut, puts a rest there that is as long as in a real match, runs the points
engine again on the saved ball and player boxes, and scores the result against the on-screen scoreboard. The rests are empty
(nobody walks or picks up balls), so real recordings are a bit harder than this. How long each one is comes from the
scoreboard (a point ended there or not), as it would in a real match.
"""
import argparse
from collections import deque
import contextlib
import io
import itertools
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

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
import play_judge  # noqa: E402
import point_finder  # noqa: E402
import rally_outcomes  # noqa: E402
import score_vs_scoreboard  # noqa: E402
import serve_formation  # noqa: E402

# Seconds without play in the one uncut, hand-timed match (ground_truth_points.csv), in order: from a missed first serve to
# the second one, and from the end of a point to the next serve. The clips still hold about CLIP_ENDS_S of it.
BEFORE_SECOND_SERVE_S = 7.8, 12.0, 6.4, 5.1, 5.0, 5.2
AFTER_POINT_S = 10.5, 24.7, 21.7, 23.7, 19.9, 16.5, 21.7, 23.0, 20.7, 20.5, 19.7, 12.7, 21.7
CHANGE_ENDS_S = 58.6, 104.7, 60.6, 47.6, 71.6, 57.0, 69.6      # ... when the players change ends (two uncut matches with a scoreboard)
CLIP_ENDS_S = 3.0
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


def sudden_changes(change):
    """Frames where the picture changes at once, and more than in any of the 20 around it."""
    step, over = change.T
    found = []
    for i in np.flatnonzero((step > 8) & (step > 0.75 * over)):
        around = np.sort(np.r_[step[max(i - 10, 0):i], step[i + 1:i + 11]])
        if len(around) == 20 and step[i] >= around[-1] and step[i] > 1.3 * around[-2]:
            found.append(i)
    return np.array(found, int)


def _from(marks, t):
    """How far t is from the nearest of the marks."""
    return np.abs(np.asarray(marks, float) - t).min(initial=np.inf)


def board_delay(change, ends, fps):
    """Seconds from a sudden change of the picture to the board changing, NaN where the two do not go together. Nearly all of
    these videos cut to the next point as the board changes; in one the board just changes while the picture runs on."""
    sudden = sudden_changes(change)

    def share(delay):
        return np.mean([_from(sudden, t - delay * fps) <= 0.5 * fps for t in ends])

    enough = max(0.5, 2 * len(sudden) / len(change) * fps)            # twice as often as any stretch of 1 s holds one
    if share(0) > enough:
        return 0
    delay = max(np.arange(-5, 11) / 10, key=share)
    return delay if share(delay) > enough else np.nan


def between_points(cuts, change, ends, fps):
    """The cuts, and one more wherever a point ended (ends: frames where the board changes) and none was found: in a real
    match the players rest there. The new cut is the most sudden change of the picture there."""
    step, over = change.T
    delay = board_delay(change, ends, fps)
    if np.isnan(delay):
        return cuts
    more = []
    for t in np.asarray(ends) - delay * fps:
        near = np.arange(max(int(t - 0.5 * fps), 0), min(int(t + 0.5 * fps), len(step)))
        sudden = near[step[near] > 0.75 * over[near]]
        if len(sudden) and _from(cuts, t) > fps:
            more.append(sudden[step[sudden].argmax()])
    return np.unique(np.r_[cuts, np.array(more, int)])


def with_rests(n, cuts, truth, fps, near=()):
    """The number each of the video's n frames gets when the rests are put back at the cuts. Where the board changes a point
    ended; at the other cuts a second serve comes next. Past the last point the board follows, every cut counts as an end.
    near: who is at the near end in each point; when that changes the players sit down."""
    ends = score_vs_scoreboard.point_ends(truth, cuts, fps)
    change_ends = {e for e, a, b in zip(ends, near, near[1:]) if a != b}
    after, before, change = (itertools.cycle(s) for s in (AFTER_POINT_S, BEFORE_SECOND_SERVE_S, CHANGE_ENDS_S))
    kind = [change if c in change_ends else after if c in ends or c > ends.max() else before for c in cuts]
    rest = [int(max(next(k) - CLIP_ENDS_S, WAIT_S) * fps) for k in kind]
    return np.arange(n) + np.r_[0, np.cumsum(rest)].astype(int)[np.searchsorted(cuts, np.arange(n), side="right")]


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


def ends_right(vid, out, cuts, after_point, fps):
    """(rallies with a winner that have the players at the right ends, all of them); right = as in the first of them."""
    truth = score_vs_scoreboard.load_truth(vid)
    near = score_vs_scoreboard.sides(truth, vid)
    called = out[out.winner.isin(["near", "far"])].sort_values("start_frame")
    at = np.searchsorted(score_vs_scoreboard.point_ends(truth, cuts, fps), (called.start_frame + called.end_frame) / 2)
    swaps = called.swapped if "swapped" in out else [False] * len(called)      # without it nobody changes ends (scoring.by_player)
    pairs = [(near[k], swapped) for k, swapped in zip(at, swaps) if after_point <= k < len(near)]
    return sum((n == pairs[0][0]) == (s == pairs[0][1]) for n, s in pairs), len(pairs)


def load(vid, marked_at, doubles, cut=True, until_point=None, hold_still=False, run=None):
    """Everything saved about a match, in the marked view, on the clock with the rests put back (cut=False: an uncut match, which
    has them). later: the number each of the video's frames gets on that clock."""
    folder = ROOT / "Training/exam_runs" / vid
    video = folder / "video_30fps_1080p.mp4"
    fps, seconds = camera_steady.probe(video)
    config.MATCH_TYPE = "doubles" if doubles else "singles"
    score_vs_scoreboard.APP_FPS = fps
    path = camera_steady.load_path(folder / "camera_path.json")
    boxes = pd.read_csv(folder / "raw_players_1080p.csv").dropna().reset_index(drop=True)
    balls, people = (camera_steady.steady(d, *path, fps, 1920, 1080)
                     for d in (pd.read_csv((run or folder / "m3_1080") / "raw_ball.csv"), boxes))
    m = SimpleNamespace(video=video, fps=fps, boxes=boxes, steadied=people, court=np.load(folder / "image_to_court_1080p.npy"), cuts=None)
    m.truth = truth = score_vs_scoreboard.load_truth(vid)
    if until_point:
        end = truth.time_s[truth.point == until_point].iloc[0] * fps + 1
        balls, people = (d[d.frame <= end] for d in (balls, people))
    m.cam = point_finder.find_camera(video, m.court, people, fps, path, marked_at * seconds)
    if cut:
        change = picture_change(video)
        m.cuts = between_points(find_cuts(change, people, m.court, doubles), change, truth.time_s * fps, fps)
        m.later = with_rests(len(change), m.cuts, truth, fps, score_vs_scoreboard.sides(truth, vid))
    else:
        m.later = np.arange(int(max(balls.frame.max(), people.frame.max())) + 1)
    looks = folder / "looks.npz"                        # from train_play_judge.py look
    looks = dict(np.load(looks)) if looks.exists() else None
    m.balls, m.people, m.looks = (None if d is None else _on_clock(d, m.later) for d in (balls, people, looks))
    if hold_still:
        m.people = waiting(m.people, m.later[np.r_[0, m.cuts]], fps)
    return m


def _on_clock(table, later):
    if isinstance(table, dict):
        keep = table["frame"] < len(later)
        return {k: later[v[keep]] if k == "frame" else v[keep] for k, v in table.items()}
    return table[table.frame < len(later)].assign(frame=lambda d: later[d.frame.to_numpy(int)])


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
    m = load(a.vid, a.marked_at, a.doubles, until_point=a.until_point, hold_still=a.waiting, run=a.run)
    fps, later = m.fps, m.later
    unseen = ROOT / "Training/exam_runs" / a.vid / "play.npz"
    if unseen.exists():                                     # a match the app's play_judge learned from: ask networks that never saw it
        said = np.load(unseen)
        play_judge.evidence = lambda looks, players, cam, fps, balls, doubles, frames: play_judge.per_frame(
            said["frames"], said["play"], said["hit"], fps, frames)
    with contextlib.redirect_stdout(io.StringIO()):
        events = point_finder.find_events(m.balls, m.people, m.court, 1920, m.cam, fps, a.workers, a.doubles,
                                          PausedSound(m.video, later, fps), looks=m.looks)
    unpaused = lambda frames: np.searchsorted(later, frames, side="right") - 1       # back to the video's own frames
    filmed = events.assign(frame=unpaused(events.frame))
    filmed.to_csv(a.run / "events_with_pauses.csv", index=False)                    # for train_hit_sounds.py
    swaps = end_swaps(m.video, m.boxes, m.steadied, m.court, filmed)
    out = rally_outcomes.rally_outcomes(events, fps, swaps)
    for k in ("start_frame", "end_frame"):                  # where the scoreboard was read
        out[k] = unpaused(out[k])
    print(f"{len(m.cuts)} cuts, {(later[-1] + 1 - len(later)) / fps:.0f} s of rest put back{', players held still before them' if a.waiting else ''}")
    df = score_vs_scoreboard.evaluate(a.vid, events, out, m.cuts)
    df = df[df.point.between(a.after_point + 1, a.until_point or df.point.max())]
    df.to_csv(a.run / "points_with_pauses.csv", index=False)
    score_vs_scoreboard.report(a.vid, df)
    print("  right ends  %d/%d" % ends_right(a.vid, out, m.cuts, a.after_point, fps))


if __name__ == "__main__":
    main()
