"""Point winners from a video's on-screen scoreboard, so a match can be scored with no hand labels.

Works on the two-row overlays in the SCOREBOARD videos (video_splits.py): name, serve dot, one game digit per
set, then the points, either in a white box, as plain white digits (SwingVision's board, PLAIN) or white on dark
next to a yellow games box (BOXED). Every half second the board is read by matching each glyph against
labeled templates (Training/scoreboard_templates/<label>__<n>.png). A glyph that matches nothing is saved to
Training/scoreboard_templates/_unknown/ for labeling (rename the file to "<label>__<n>.png" and move it up);
rerun until none are left. Each stable change of the score is one point: the row whose score went up won it.

Output Training/score_truth/<vid>.csv: point, frame (first frame the new score shows), winner_row (0 = top
row, 1 = bottom), server_row, score_before, score_after, flag (a change the rules can't explain is flagged,
not scored).

Usage: python Training/scoreboard_truth.py <vid> [--video path] [--step 0.5]
"""
import argparse, glob, os, subprocess, sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TPL = ROOT / "Training" / "scoreboard_templates"
OUT = ROOT / "Training" / "score_truth"
BOARD = (0, 880, 760, 1070)        # x0, y0, x1, y1 in 1920x1080 frame pixels
ROWS = ((905, 980), (982, 1057))   # top and bottom row bands (same frame pixels)
MOVED_UP = {"VmAJb-1wqdE": 880}    # videos with the same board in the top corner: pixels higher
# Videos with SwingVision's board (white text on a dark panel, top left): where its rows, its serve dot and its
# digits sit, and how tall a digit is. The panel grows with the names, so each video has its own.
PLAIN = {"Zi5lvqmDCoM_s1": dict(rows=((25, 95), (108, 175)), dot=(220, 246), digits=280, tall=(24, 45), levels=(170,),
                                any_points=True),
         "5fTw6ytQS60": dict(rows=((28, 84), (90, 148)), dot=(296, 322), digits=360, tall=(20, 40)),
         "lTyVR5LnRr8": dict(rows=((22, 64), (70, 110)), dot=(336, 362), digits=376, tall=(13, 34)),
         "JjTnY3O61Jw": dict(rows=((24, 74), (80, 130)), dot=(314, 342), digits=366, tall=(18, 38)),
         "7xlUkHCd-gU": dict(rows=((22, 62), (68, 110)), dot=(310, 336), digits=354, tall=(13, 34)),
         "hjDXclS8FCo": dict(rows=((25, 95), (108, 175)), dot=(254, 284), digits=320, tall=(24, 45), any_points=True),
         "oKb5BrB7vNg": dict(rows=((30, 86), (96, 152)), dot=(290, 318), digits=330, tall=(18, 38)),
         "lUI09mQGEdA": dict(rows=((28, 72), (78, 122)), dot=(322, 350), digits=370, tall=(13, 34), ends=472),
         "5lNqTW9qFqs": dict(rows=((28, 72), (78, 122)), dot=(322, 350), digits=370, tall=(13, 34)),
         "YI9KjALM9q8": dict(rows=((35, 100), (112, 175)), dot=(268, 296), digits=335, tall=(24, 45))}
# Boards with a yellow games box and white points beside it: rows, serve dot (white, or black off the panel),
# games box and points box.
BOXED = {"y5mLcMDKhA": dict(rows=((776, 838), (854, 918)), dot=(180, 205), games=(541, 604), points=(612, 706)),
         "bls_gnuo6bQ": dict(rows=((853, 917), (937, 999)), dot=(38, 74), games=(407, 470), points=(478, 572)),
         "Nt-0qipdSfk": dict(rows=((909, 954), (967, 1011)), dot=(14, 38), games=(281, 320), points=(325, 384),
                             white_games=True, black_dot=True)}
# Boards with one column per set: rows, serve dot, panel colour (hue from, to, x from, to), points and set columns with how
# their digits stand out (white, light or dark). Each has its own font.
COLUMNS = {"XD7pOGqj5AI": dict(font="gd", rows=((52, 99), (102, 149)), dot=(318, 342), panel=(60, 85, 400, 560), points=(350, 390, "dark"),
                               sets=((428, 470, "light"), (488, 530, "light"), (546, 560, "light")), tall=(13, 34)),
           "JReOUveKesY": dict(font="gd", rows=((52, 99), (102, 149)), dot=(318, 342), panel=(60, 85, 400, 560), points=(350, 390, "dark"),
                               sets=((428, 470, "light"), (488, 530, "light"), (546, 560, "light")), tall=(13, 34)),
           "aICPp4iQeTY": dict(font="gd", rows=((52, 99), (102, 149)), dot=(318, 342), panel=(110, 130, 400, 480), points=(350, 390, "white"),
                               sets=((428, 470, "white"), (488, 530, "white")), tall=(13, 34), dot_is="green"),
           "mqlqrA7Vk7Q": dict(font="tq", rows=((65, 142), (149, 222)), dot=(70, 104), panel=(85, 100, 488, 562), points=(572, 672, "white"),
                               sets=((360, 420, "light"), (424, 482, "light"), (490, 560, "white")), tall=(34, 64))}
KP_SPORT = dict(font="kp", rows=((942, 991), (998, 1047)), dot=(183, 217), panel=(65, 95, 400, 520), points=(643, 692, "dark"),
                sets=((525, 559, "lime"), (562, 597, "lime"), (600, 634, "lime")), tall=(17, 34))      # uncut clay matches
UNCUT = {vid: KP_SPORT for vid in ("XQ0P5aH3Kes", "ZXs7vniJpKI", "swv1gRRUvMQ", "585n41Iksh0", "Xb0Y4lmUQIk", "TCiGekz3NIA",
                                   "vYhlvjCenpM", "zTlspiz7vRg", "vwCpyqR7FtY")}
COLUMNS |= UNCUT
SETTLE_S = 8.0                     # somebody types these scores in: the shorter one stood, the likelier it was half typed
CLIP_TAIL_S = 2.0                  # its score changes this long before each point's clip ends
PLAIN_BOARD = (0, 10, 600, 185)
DIGIT_X0 = 440                     # game digits sit right of the names and the serve dot
GLYPH = (24, 40)                   # w, h of a normalized glyph
MATCH_MAX = 0.12                   # mean pixel disagreement allowed for a template match
POINTS = {"0": 0, "15": 1, "30": 2, "40": 3, "A": 4}


FONTS = ("sv", "bx", *(b["font"] for b in COLUMNS.values()))        # templates of a font start with its two letters


def board_of(vid):
    """(layout, font) of a video's scoreboard; ({}, "") = the board with a white points box."""
    for boards, font in ((PLAIN, "sv"), (BOXED, "bx"), (COLUMNS, "")):
        if vid in boards:
            return boards[vid], font or boards[vid]["font"]
    return {}, ""


def norm(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    g = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8) * 255
    return cv2.resize(g, GLYPH, interpolation=cv2.INTER_AREA) > 127


def load_templates():
    tpl = []
    for p in sorted(TPL.glob("*.png")):
        tpl.append((p.name.split("__")[0], cv2.imread(str(p), 0) > 127))
    return tpl


def read_glyph(g, tpl, unknown):
    best, lab = 1.0, None
    for name, t in tpl:
        d = np.mean(g != t)
        if d < best:
            best, lab = d, name
    if best <= MATCH_MAX:
        return lab
    for u in unknown:
        if np.mean(g != u) <= MATCH_MAX:
            return None
    unknown.append(g)
    return None


def read_row(img, hsv, band, tpl, unknown):
    """(games list, points label, has serve dot) for one row, or None when the board isn't there."""
    y0, y1 = band[0] - BOARD[1], band[1] - BOARD[1]
    row, rhsv = img[y0:y1], hsv[y0:y1]
    white = (rhsv[..., 2] > 200) & (rhsv[..., 1] < 50)
    col = white.mean(axis=0) > 0.55                     # the white points box fills its columns
    xs = np.nonzero(col)[0]
    xs = xs[xs > DIGIT_X0]
    if len(xs) < 40:
        return None
    bx0, bx1 = xs.min(), xs.max()
    if bx1 - bx0 > 160:
        return None
    ys = np.nonzero(white[:, bx0:bx1 + 1].mean(axis=1) > 0.5)[0]
    if len(ys) < 20:
        return None
    inner = row[ys.min() + 5:ys.max() - 4, bx0 + 5:bx1 - 4]   # inside the white box, borders left out
    dark = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY) < 110
    g = norm(dark)
    pts = "blank" if g is None else read_glyph(g, tpl, unknown)
    dot = ((rhsv[..., 0] > 15) & (rhsv[..., 0] < 40) & (rhsv[..., 1] > 120) & (rhsv[..., 2] > 120))[:, 380:DIGIT_X0 + 20].sum() > 40
    digits = white[:, DIGIT_X0:bx0 - 6].astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(digits)
    comps = sorted((s[0], i) for i, s in enumerate(stats) if i and s[3] > 25 and s[4] > 60)
    games = []
    for x, i in comps:
        gg = norm(lab == i)
        games.append(read_glyph(gg, tpl, unknown) if gg is not None else None)
    return games, pts, dot


def digits_in(mask, tall, tpl, unknown, x0=0, gap=4):
    """Numbers (as strings) made of the glyphs in a mask, left to right, or None when a glyph has no template."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    numbers, right = [], -99
    for x, i in sorted((q[0], i) for i, q in enumerate(stats) if i and q[0] > x0 and tall[0] < q[3] < tall[1]):
        if numbers and x - right > gap * stats[i][3]:    # past the end of the panel
            break
        d = read_glyph(norm(lab == i), tpl, unknown)
        if d is None:
            return None
        if x - right < 0.45 * stats[i][3]:
            numbers[-1] += d[2:]
        else:
            numbers.append(d[2:])
        right = x + stats[i][2]
    return numbers


def read_plain_row(img, hsv, board, row, tpl, unknown):
    """read_row for SwingVision's board. Its digits get their own templates, one per digit ("sv0" to "sv9")."""
    y0, y1 = (y - PLAIN_BOARD[1] for y in board["rows"][row])
    d0, d1 = board["dot"]
    if hsv[8:14, 60:340, 2].mean() > 110:               # no dark panel
        return None
    for level in board.get("levels", (170, 150, 135, 195)):                  # thin strokes fade when a bright sky shows through the panel
        white = ((hsv[y0:y1, :, 2] > level) & (hsv[y0:y1, :, 1] < 60)).astype(np.uint8)
        white[:, board.get("ends", white.shape[1]):] = 0      # trees in the sun beside the panel
        numbers = digits_in(white, board["tall"], tpl, unknown, board["digits"])
        if not numbers or len(numbers) < 2:
            continue
        points = numbers[-1].replace("AD", "A")
        if points in POINTS or numbers[-2] == "6" and points.isdigit() or board.get("any_points"):   # not "5" for 15
            dot = any(d0 <= x and x + w <= d1 and 3 <= w <= 14 and 3 <= h <= 14
                      for x, _, w, h, _ in cv2.connectedComponentsWithStats(white)[2][1:])
            return numbers[:-1], points, dot
    return None


def read_boxed_row(img, hsv, board, row, tpl, unknown):
    """read_row for the board with a yellow games box ("bx0" to "bx9")."""
    y0, y1 = board["rows"][row]
    (g0, g1), (p0, p1), (d0, d1) = board["games"], board["points"], board["dot"]
    box = hsv[y0:y1, g0:g1]
    if ((box[..., 0] > 15) & (box[..., 0] < 32) & (box[..., 1] > 150)).mean() < 0.3:
        return None
    white = (hsv[..., 2] > 170) & (hsv[..., 1] < 70)
    tall = (0.35 * (y1 - y0), 0.95 * (y1 - y0))
    games = digits_in(white[y0:y1, g0:g1] if board.get("white_games") else box[..., 2] < 110, tall, tpl, unknown)
    points = digits_in(white[y0:y1, p0:p1], tall, tpl, unknown)
    if not games or not points:
        return None
    dot = ((hsv[y0:y1, d0:d1, 2] < 60) if board.get("black_dot") else white[y0:y1, d0:d1]).sum() > 20
    return ["".join(games)], "".join(points).replace("AD", "A"), bool(dot)


def read_column_row(img, hsv, board, row, tpl, unknown):
    """read_row for a board with one column per set."""
    band = slice(*board["rows"][row])
    img, hsv = img[band], hsv[band]
    h0, h1, x0, x1 = board["panel"]
    panel = (hsv[..., 0] >= h0) & (hsv[..., 0] <= h1) & (hsv[..., 1] > 90)
    if panel[:, x0:x1].mean() < 0.3:
        return None
    high = img.max(axis=2)
    masks = {"white": img.min(axis=2) > 170, "light": high > 130, "dark": high < 130,
             "green": (hsv[..., 0] > 50) & (hsv[..., 0] < 70) & (high > 200),
             "lime": (hsv[..., 0] > 28) & (hsv[..., 0] < 50) & (hsv[..., 1] > 110) & (high > 130)}
    on_board = lambda c: (panel | (high < 90))[:, c[0]:c[1]].mean() > 0.3
    read = lambda c: digits_in(masks[c[2]][:, c[0]:c[1]], board["tall"], tpl, unknown)
    sets, points = [read(c) if on_board(c) else [] for c in board["sets"]], read(board["points"])
    if None in sets or not points or not any(sets):
        return None
    dot = masks[board.get("dot_is", "light")][8:-8, board["dot"][0]:board["dot"][1]].mean() > 0.1
    return ["".join(n) for n in sets if n], "".join(points).upper().replace("AD", "A"), bool(dot)


def sample(video, step, vid):
    """ffmpeg decodes once and hands over only the board area, every step seconds (seeking 4K is too slow)."""
    board, font = board_of(vid)
    x0, y0, x1, y1 = PLAIN_BOARD if vid in PLAIN else (0, 0, 760, 1080) if board else BOARD
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    w, h = x1 - x0, y1 - y0
    proc = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video), "-an", "-vf",
                             f"fps=1/{step},scale=1920:1080:flags=area,crop={w}:{h}:{x0}:{y0 - MOVED_UP.get(vid, 0)}",
                             "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    tpl = [t for t in load_templates() if (t[0][:2] if t[0][:2] in FONTS else "") == font]
    read = read_plain_row if vid in PLAIN else read_boxed_row if vid in BOXED else read_column_row
    unknown, rows, i = [], [], 0
    while True:
        buf = proc.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        img = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        if board:
            top, bot = (read(img, hsv, board, r, tpl, unknown) for r in (0, 1))
        else:
            top, bot = (read_row(img, hsv, b, tpl, unknown) for b in ROWS)
        rows.append((int(round(i * step * fps)), top, bot))
        i += 1
    if proc.wait():
        raise RuntimeError(f"ffmpeg stopped before the end of {video}")
    return fps, rows, unknown


def state_of(top, bot):
    if top is None or bot is None:
        return None
    (g0, p0, d0), (g1, p1, d1) = top, bot
    if None in g0 or None in g1 or p0 is None or p1 is None or len(g0) != len(g1) or not g0:
        return None
    return (tuple(g0), p0, tuple(g1), p1, 0 if d0 and not d1 else 1 if d1 and not d0 else None)


def pval(p):
    if p in POINTS:
        return POINTS[p]
    return int(p) if p.isdigit() else None


def game_winner(dg, points):
    """Row whose games went up by one, if one point could end the game or tiebreak at these points; else scores were missed."""
    if dg not in ([1, 0], [0, 1]):
        return None
    own, other = pval(points[dg.index(1)]), pval(points[dg.index(0)])
    if own is None or other is None:
        return None
    won = own >= 6 and own > other or points[dg.index(1)] in ("40", "A") and own >= other
    return dg.index(1) if won else None


def winner(a, b):
    """Row that won the point taking score a to b, or None if the change isn't one point."""
    ga, pa, gb, pb = (a[0], a[2]), (a[1], a[3]), (b[0], b[2]), (b[1], b[3])
    if ga != gb and pb != ("0", "0"):                    # a game ended and the next one is under way: more than one point
        return None
    if len(ga[0]) != len(gb[0]):                         # a set ended: a new set column appeared
        if len(gb[0]) != len(ga[0]) + 1:
            return None
        dg = [int(gb[r][len(ga[r]) - 1]) - int(ga[r][-1]) for r in (0, 1)]
        return game_winner(dg, pa)
    dg = [int(gb[r][-1]) - int(ga[r][-1]) for r in (0, 1)]
    if any(int(x) != int(y) for r in (0, 1) for x, y in zip(ga[r][:-1], gb[r][:-1])):
        return None
    if dg != [0, 0]:
        return game_winner(dg, pa)
    va, vb = [pval(p) for p in pa], [pval(p) for p in pb]
    if None in va or None in vb:
        return None
    d = [vb[r] - va[r] for r in (0, 1)]
    if d in ([1, 0], [0, 1]):
        return d.index(1)
    if d == [-1, 0] and va == [4, 3]:                   # A-40 back to deuce: bottom row won
        return 1
    if d == [0, -1] and va == [3, 4]:
        return 0
    return None


def after(s, row, advantage=False):
    """The scores that can follow s when this row wins a point (new set column or not yet). advantage: the board shows an A."""
    games, points = [list(s[0]), list(s[2])], [s[1], s[3]]
    own, other = pval(points[row]), pval(points[1 - row])
    if own is None or other is None:
        return []
    show = lambda g, p: (tuple(g[0]), p[0], tuple(g[1]), p[1])
    if games[0][-1] == games[1][-1] == "6" or set(points) - set(POINTS):          # tiebreak
        points[row] = str(own + 1)
        out, over = [show(games, points)], own + 1 >= 7 and own + 1 >= other + 2
    elif own == 4 or own == 3 and other < 3:
        out, over = [], True
    elif other == 4:
        return [show(games, ["40", "40"])]
    else:
        points[row] = ("15", "30", "40", "A")[own]
        out, over = [show(games, points)], own == 3 and not advantage
    if over:
        games[row][-1] = str(int(games[row][-1]) + 1)
        out += [show(games, "00"), show([games[0] + ["0"], games[1] + ["0"]], "00")]
    return out


def points_between(a, b, advantage=False, most=6):
    """How few points take score a to b, None if more than `most`."""
    seen = {a}
    for n in range(1, most + 1):
        seen = {q for s in seen for row in (0, 1) for q in after(s, row, advantage)}
        if b in seen:
            return n
    return None


def settle(stable, fps):
    """Somebody types these scores in: some are half typed, corrected later, or two points late. Keep the scores that make the most
    sensible match together, each with the frame the board first moved away from the one before."""
    stable = [(f, s) for k, (f, s) in enumerate(stable) if k == 0 or s[:4] != stable[k - 1][1][:4]]
    advantage = any("A" in s[:4] for _, s in stable)
    left_out = [min((g - f) / fps / SETTLE_S, 4) for (f, _), (g, _) in zip(stable, stable[1:])] + [2]      # what that costs
    before = np.r_[0, np.cumsum(left_out)]
    best, back = list(before[:-1]), [None] * len(stable)
    for j, (_, b) in enumerate(stable):
        for i in range(max(j - 12, 0), j):
            n = points_between(stable[i][1][:4], b[:4], advantage)
            cost = best[i] + before[j] - before[i + 1] + (0 if n == 1 else 0.6 + 0.2 * n if n else 6)
            if cost < best[j]:
                best[j], back[j] = cost, i
    j = min(range(len(stable)), key=lambda j: best[j] + before[-1] - before[j + 1])
    kept = []
    while j is not None:
        kept.append((stable[j if back[j] is None else back[j] + 1][0], stable[j][1]))
        j = back[j]
    kept = kept[::-1]
    return [a for a, b in zip(kept, kept[1:]) if b[0] - a[0] >= SETTLE_S * fps] + kept[-1:]      # no point is that short: typed late


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vid")
    ap.add_argument("--video")
    ap.add_argument("--step", type=float, default=0.5)
    a = ap.parse_args()
    video = a.video or glob.glob(str(ROOT / "Training" / "*" / f"{a.vid}*.mp4"))[0]
    fps, rows, unknown = sample(video, a.step, a.vid)
    if unknown:
        d = TPL / "_unknown"
        d.mkdir(parents=True, exist_ok=True)
        for i, g in enumerate(unknown):
            cv2.imwrite(str(d / f"{board_of(a.vid)[1]}{a.vid}_{i:03d}.png"), g.astype(np.uint8) * 255)
        print(f"{len(unknown)} unknown glyphs saved to {d}; label them and rerun")
    states = [(f, state_of(t, b)) for f, t, b in rows]
    stable, last, run = [], None, []
    for f, s in states:                                  # a score counts once it shows on 2 samples in a row
        if s is None:
            run = []
            continue
        run = run + [(f, s)] if run and run[-1][1] == s else [(f, s)]
        if len(run) == 2 and s != last:
            stable.append(run[0])
            last = s
    if a.vid in UNCUT:
        stable = settle(stable, fps)
    out, tail = [], round(CLIP_TAIL_S * fps) if a.vid in PLAIN else 0
    for (f0, s0), (f1, s1) in zip(stable, stable[1:]):
        w, skipped = winner(s0, s1), 0 < f1 - f0 <= tail     # the next clip already opens on a later score
        if skipped:
            w = None
        f1 += 0 if skipped else tail
        out.append({"point": len(out) + 1, "frame": f1, "time_s": round(f1 / fps, 1), "winner_row": w,
                    "server_row": s0[4], "score_before": str(s0), "score_after": str(s1),
                    "flag": "" if w is not None else "not shown" if skipped else "unexplained"})
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(out)
    df.to_csv(OUT / f"{a.vid}.csv", index=False)
    print(f"{a.vid}: {len(stable)} scores, {len(df)} changes, {int((df.flag == '').sum()) if len(df) else 0} "
          f"points read, {int((df.flag != '').sum()) if len(df) else 0} flagged; fps {fps:.2f}")


if __name__ == "__main__":
    main()
