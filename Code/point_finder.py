"""Raw detections -> hits, bounces and serves with the right player on each, for the whole match.

camera in 3D (court_camera) + serve formations (serve_formation) + 3D ball flights (ball_flight).
Returns None when the camera can't be worked out well enough; the caller then uses the older 2D step (analysis.py).
"""
import cv2
import numpy as np
import pandas as pd

import ball_flight
import ball_linker
import camera_steady
import config
import court_camera
import court_finder
import hit_sounds
import next_court
import play_judge
import player_ends
import point_rules
import serve_formation
import video_cuts

WIDTH = 3840                 # pixel settings are for 4K; smaller videos are scaled up to it
MIN_COVERAGE = 0.5           # share of the court lines and net the camera must explain (faint lines: 0.55 with a camera 1 cm off)
SURE_COVERAGE = 0.8          # below this it is worked out on other moments of the match as well
OTHER_MOMENTS = (0.2, 0.4, 0.6, 0.8)             # of the video
BETTER = 0.02                # the marked court stays unless the app's own find explains the picture better than this
FORMATION_BEFORE, FORMATION_AFTER = 20, 75       # frames around a formation in which its serve is hit
CUT_SLACK = 10
HEIGHTS = dict(hit=100.0, net=60.0, bounce=3.0)       # cm: about where the ball is at such an event
SEEN_NEAR = 4                # frames: a ball seen this close to an event shows where it was

BALL_XY = ["pixel_x", "pixel_y", "x1", "y1", "x2", "y2"]


def _in_4k(image):
    h, w = image.shape[:2]
    return image if w == WIDTH else cv2.resize(image, (WIDTH, round(h * WIDTH / w)), interpolation=cv2.INTER_CUBIC)


def fit_camera(image_to_court, image, players=None):
    """The 3D camera behind the marked view, from the court matrix sharpened on the picture. In 4K pixels."""
    s = WIDTH / image.shape[1]
    image = _in_4k(image)
    to_court = np.asarray(image_to_court, float) @ np.diag([1 / s, 1 / s, 1.0])
    H = np.diag([1920 / WIDTH, 1920 / WIDTH, 1.0]) @ np.linalg.inv(to_court)
    mask = [] if players is None else (players[["x1", "y1", "x2", "y2"]].to_numpy(float) * s).tolist()
    return court_camera.calibrate(H / H[2, 2], (WIDTH, image.shape[0]), image, mask)


def find_camera(video, image_to_court, players, fps, path=None, marked_at=0.0):
    """The camera behind the marked view, or None when there is no picture. players: boxes in the marked view.
    In one picture faint lines can be too hard to see, or somebody stands on them: then the best of a few moments counts,
    as long as it is known how the phone moved since (path). The court may also be marked badly: then the app's own find counts."""
    def picture(seconds):
        image = _picture(video, seconds)
        if image is None:
            return None
        if seconds != marked_at:
            height, width = image.shape[:2]
            move = camera_steady.to_marked_view(seconds, *path, width, height)
            if move is None:
                return None
            image = cv2.warpPerspective(image, move, (width, height))
        return image

    def look(seconds):
        image = picture(seconds)
        return None if image is None else fit_camera(image_to_court, image, players[(players.frame - seconds * fps).abs() <= 1])

    marked = look(marked_at)
    if marked is None or marked.coverage >= SURE_COVERAGE:
        return marked
    clearest, best = marked_at, marked
    for share in OTHER_MOMENTS if path else ():
        seconds = share * camera_steady.probe(video)[1]
        camera = look(seconds)
        if camera is not None and camera.coverage >= SURE_COVERAGE:
            return camera
        if camera is not None and camera.coverage > best.coverage:
            clearest, best = seconds, camera
    found = court_finder.find_camera(_in_4k(picture(clearest)))
    return found if found is not None and found.coverage > best.coverage + BETTER else best


def _scaled(df, cols, s):
    df = df.copy()
    cols = [c for c in cols if c in df]
    df[cols] = df[cols].astype(float) * s
    return df


def find_events(balls, players, image_to_court, width, camera, fps=config.TRACKER_FRAME_RATE, workers=1, doubles=False, sound=None,
                only_cuts=None, looks=None, path_to=None):
    """balls: every ball box; players: every player box (both in the marked view, `width` pixels wide).
    camera: from fit_camera. sound: hit_sounds.Sound of the video. only_cuts: a list of frames ->
    those where the video was really cut. looks: from player_looks. path_to: a file for ball_path. -> rally_events_resolved rows."""
    s = WIDTH / width
    balls, players = _scaled(balls, BALL_XY, s), _scaled(players, ["x1", "y1", "x2", "y2"], s)
    balls = balls[ball_flight.over_our_court(camera, balls[["pixel_x", "pixel_y"]].to_numpy(float),
                                             ball_flight.ball_size(balls), ball_flight.ALLEY if doubles else 0.0)].reset_index(drop=True)
    balls = balls[~next_court.left_out(balls, camera)].reset_index(drop=True)
    if not len(balls) or not len(players):
        return None
    players = players[~ball_flight.onlookers(players, camera, fps, doubles)].reset_index(drop=True)
    total = int(max(balls.frame.max(), players.frame.max())) + 1
    linked = pd.DataFrame(ball_linker.link_ball_detections(balls.to_dict("records"), total, frame_w=WIDTH))
    linked["type"] = "ball"

    team = None
    if doubles:
        team = ball_flight.team_positions(players, camera)
        back = ball_flight.deepest(team, total)
        tr = {"near": back[:, 0], "far": back[:, 1], "partner": ball_flight.partners(team, total)}
    else:
        tr = serve_formation.tracks(players, np.asarray(image_to_court, float) @ np.diag([1 / s, 1 / s, 1.0]))
    lineups = serve_formation.formations(tr, fps)
    play = play_judge.evidence(looks, players, camera, fps, balls, doubles, total)
    setups = [(f["start"], f["end"], f["side"]) for f in lineups]
    events = ball_flight.find_events(linked, players, camera, fps, balls, setups, workers, team, sound, play)
    if not len(events):
        return None
    suspects = _between_pieces(events, serve_formation.cuts(tr), fps)
    if only_cuts:
        suspects = only_cuts(suspects)
    elif doubles:
        suspects = []                # partners swap places, which looks like a cut
    events = point_rules.without_dead_touches(add_formations(events, lineups, suspects), doubles)
    ends = player_ends.chances(looks, players, camera, fps, balls, doubles, events)
    if ends:
        events["swapped"] = events.rally_id.map(ends)
    if path_to:
        np.save(path_to, ball_path(linked, events, camera, total))
    return events


def ball_path(linked, events, camera, frames):
    """(frames, 3) where the ball is in the picture (WIDTH pixels wide), and whether that is known just then or only from
    before and after. While it is out of sight, the engine's own hits and bounces show the way."""
    linked = linked.dropna(subset=["pixel_x"])
    seen = linked.frame.to_numpy(int)
    known = events[events.event_type.isin(list(HEIGHTS)) & events.table_x.notna()]
    when = known.frame.to_numpy(int)
    at = camera.project(np.c_[known.table_x, known.table_y, known.event_type.map(HEIGHTS)])[0]
    after = np.searchsorted(seen, when)
    apart = np.minimum(*(np.abs(seen[np.clip(after - k, 0, len(seen) - 1)] - when) for k in (0, 1)))
    room = 500
    use = (apart > SEEN_NEAR) & np.isfinite(at).all(1) & (at > -room).all(1) & (at < np.array(camera.size) + room).all(1)
    f, xy = np.r_[seen, when[use]], np.r_[linked[["pixel_x", "pixel_y"]].to_numpy(float), at[use]]
    order, now = np.argsort(f, kind="stable"), np.arange(frames)
    return np.stack([*(np.interp(now, f[order], xy[order, k]) for k in (0, 1)), np.isin(now, f)], 1)


def _picture(video, seconds):
    cap = cv2.VideoCapture(str(video))
    if seconds:
        cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    ok, image = cap.read()
    cap.release()
    return image if ok else None        # HDR too: in normal colour the white lines stand out less from a sunny court


def run(balls, players, image_to_court, video, fps, path=None, marked_at=0.0, workers=1, doubles=False, looks=None, path_to=None):
    """The whole step for one video. balls, players: raw boxes in the video's own pixels; path: camera_steady path;
    marked_at: the second of the video the court was marked on; looks: from player_looks; path_to: a file for
    ball_path. -> events, or None when the older step should be used."""
    image = _picture(video, marked_at)
    if image is None or not len(balls) or not len(players):
        return None
    height, width = image.shape[:2]
    if path:
        balls, players = (camera_steady.steady(d, *path, fps, width, height) for d in (balls, players))
    camera = find_camera(video, image_to_court, players, fps, path, marked_at)
    print(f"camera explains {camera.coverage:.0%} of the court lines and net: {camera.describe()}")
    if camera.coverage < MIN_COVERAGE:
        return None
    return find_events(balls, players, image_to_court, width, camera, fps, workers, doubles, hit_sounds.Sound(video),
                       lambda frames: video_cuts.real_cuts(video, frames, workers), looks, path_to)


def _between_pieces(events, frames, fps):
    """Those between two pieces of play close enough together to be one point."""
    pieces = events.groupby("rally_id").frame.agg(["min", "max"]).sort_values("min").to_numpy()
    gaps = [(a[1] - CUT_SLACK, b[0] + CUT_SLACK) for a, b in zip(pieces, pieces[1:]) if b[0] - a[1] <= point_rules.SECOND_SERVE_S * fps]
    return [f for f in frames if any(a < f <= b for a, b in gaps)]


def add_formations(events, lineups, cuts):
    """Which serve formation each rally followed, and whether the video was cut just before it (see point_rules)."""
    rows, prev_end = [], None
    for rid, g in events.groupby("rally_id", sort=True):
        hits = g.frame[g.event_type == "hit"]
        start = int(hits.min() if len(hits) else g.frame.min())
        fits = [i for i, f in enumerate(lineups) if f["start"] - FORMATION_BEFORE <= start <= f["end"] + FORMATION_AFTER]
        f = lineups[max(fits, key=lambda i: lineups[i]["start"])] if fits else None
        rows.append(dict(rally_id=rid, formation=max(fits, key=lambda i: lineups[i]["start"]) if fits else -1,
                         formation_side=f["side"] if f else "", formation_deuce=bool(f and f["deuce"]),
                         cut_before=prev_end is not None and any(prev_end - CUT_SLACK < c <= start + CUT_SLACK for c in cuts)))
        prev_end = int(g.frame.max())
    return events.merge(pd.DataFrame(rows, columns=["rally_id", "formation", "formation_side", "formation_deuce", "cut_before"]),
                        on="rally_id")
