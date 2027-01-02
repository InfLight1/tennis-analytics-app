"""Follow the score through a match, and use it to correct single points.

A tennis game limits who can have won each point: the serve only changes hands when somebody has won the game, the first
point is served from the deuce side and the next from the other, and the players change ends after the odd games. The app
reads each of those a little wrongly now and then, but one wrong reading rarely fits the score. This goes through every
possible course of the match and weighs it against all readings together (a hidden Markov model over the scoreboard).

A point the app missed and a rally that was no point both cost something but are allowed. A tiebreak has its own order of
serves and ends, but anybody can win its points, so their winners stay as they were read. Before a match players practise
serves, again and again from one spot, and hit up: those are no points. When no games fit (a drill, points to 21), only who
served is corrected, and the winners stay as they were read.

When the score was called out loud before the serves (score_calls), that counts too, if it fits the course of the match.
"""
import numpy as np
import pandas as pd

import config
import score_calls
from point_rules import NOT_SEEN

SERVICE_BOX, SINGLES_LINE, CLEARLY_OUT = 640.0, 0.0, 15.0           # cm; the court map is the singles court

# How often a reading is right, counted on the tuning matches.
SURE, UNSURE = 0.89, 0.62             # the winner, for calls that are not / are marked unsure
PLAYERS_CALL = 0.99                   # the winner, set by the players in the report
SERVING_TEAM = 0.56                   # doubles: the share of points the serving team wins (227 of 403); in singles it was half
SERVER, DEUCE, ENDS = 0.95, 0.90, 0.98
MISREAD_ENDS = 0.05                   # the players' looks were misread all match long ...
MISREAD_STAY = 0.97                   # ... and then the ends they tell change after any rally, this seldom
MISSED, EXTRA = 0.04, 0.03            # points the app never saw; rallies that were not a point
RESTS_S = 15.0, 45.0, 60.0            # how long nobody plays, in four classes: up to these, and longer
REST = dict(                          # how often each class comes ...
    point=(0.08, 0.84, 0.05, 0.03),              # after a point in the same game
    game=(0.05, 0.75, 0.10, 0.10),               # after a game without a change of ends (some of them end a set)
    change=(0.03, 0.30, 0.20, 0.47),             # after a game with one: most players sit down
    extra=(0.45, 0.40, 0.05, 0.10),              # after play that was no point
    practice=(0.35, 0.45, 0.08, 0.12),           # between practice serves
    start=(0.05, 0.35, 0.15, 0.45),              # before the first point of the match
    missed=(0.02, 0.33, 0.25, 0.40))             # around a point the app never saw
NO_REST = 8.0                         # s: play this soon after a point is often a ball knocked back
DOUBT_NO_REST, DOUBT_NO_LINE_UP = 0.3, 0.4        # how often such a piece is no point, instead of EXTRA:
                                      # soon after the last one; nobody lined up to serve
DOUBT_FAULT, DOUBT_LET = 0.5, 0.2     # soon the same player lines up on the same side again: this serve landed out, or was a let
SOON_S = 17.0                         # soon: within this many seconds
PLAYED_ON = 4                         # ... unless there were more hits than this: then it was a point (18 of 18 on the tuning matches)
SET_OVER = 0.10                       # a set may end after an odd number of games: the count starts again
START_LOOSE, LOOSE_OUT = 0.1, 0.05    # the video starts with a stretch without games; it is over after this point
SAME_SPOT, SAME_ENDS = 0.8, 0.97      # the next practice serve comes from the same spot; the players stay at their ends
LINED_UP, LINED_UP_HITTING = 0.75, 0.1    # somebody is seen lining up to serve: before a point; while just hitting
LINE_UPS_SHOW = 0.5                   # ... if this video shows it before so many of its points; else not seeing it says nothing
START_AT_LOVE = 0.7                   # a video that starts in play starts with a new game
TIEBREAK = 0.03                       # a tiebreak follows this game (after 6-6, or instead of a last set)
TIEBREAK_OVER = 0.15                  # ... and is over after this point, from the 7th on
HEARD = 5.0                           # the called scores count when the match fits so much better (log) with them: 12 or more on
                                      # eight tuning matches where they are called, at most 0.5 on eight others or mixed up
SERVES_ON, OTHER_SIDE = 0.75, 0.7     # without games: the same player serves the next point too, from the other side


def _game(no_ad):
    """{(server's points, returner's points): (score if the server wins the point, score if not)}, None = game over."""
    todo, out = [(0, 0)], {}
    while todo:
        a, b = todo.pop()
        if (a, b) in out:
            continue
        nxt = []
        for x, y in ((a + 1, b), (a, b + 1)):
            if no_ad and max(x, y) == 4 or max(x, y) >= 4 and abs(x - y) >= 2:
                nxt.append(None)
            else:
                nxt.append((3, 3) if x == y == 4 else (x, y))
        out[a, b] = tuple(nxt)
        todo += [n for n in nxt if n]
    return out


class _Board:
    """All states of the scoreboard. A state: who serves (0 = the player at the near end when the video starts), whether the
    players have swapped ends, whether an odd game is being played, and the score of the game. Then the tiebreaks: who
    served first, whether the ends were swapped at its start, None, and the points played. Last, from number `loose` on, the
    states before the first game: practice serves from one of the four spots, or just hitting, at either ends."""

    def __init__(self, no_ad=False, stay=False, one_server=False):
        """no_ad: the point after deuce decides the game. stay: nobody changes ends. one_server: the same player serves on."""
        game = _game(no_ad)
        self.stay = stay
        self.scores = sorted(game)
        self.states = [(p, z, odd, s) for p in (0, 1) for z in (0, 1) for odd in (1, 0) for s in self.scores]
        games = len(self.states)
        if not one_server:
            self.states += [(p, z, None, k) for p in (0, 1) for z in (0, 1) for k in range(24)]
        at = {s: i for i, s in enumerate(self.states)}
        n = len(self.states)
        now = [(p, z, sum(s)) if odd is not None else ((p + (s + 1) // 2) % 2, z if stay else (z + s // 6) % 2, s)
               for p, z, odd, s in self.states]                  # (serving now, ends swapped now, points played)
        loose = [(near, z, deuce) for z in (False, True) for near, deuce in
                 ((True, True), (True, False), (False, True), (False, False), (None, None))]          # None: just hitting
        self.loose, self.hitting = n, np.array([False] * n + [near is None for near, _, _ in loose])
        self.near_serves = np.array([p == z for p, z, _ in now] + [near is True for near, _, _ in loose])
        self.swapped = np.array([z == 1 for _, z, _ in now] + [z for _, z, _ in loose])
        self.deuce = np.array([k % 2 == 0 for _, _, k in now] + [deuce is True for _, _, deuce in loose])
        self.love = np.array([s == (0, 0) for _, _, _, s in self.states] + [False] * len(loose))
        self.moves = {kind: np.zeros((2, n + len(loose), n + len(loose)))          # [server won, returner won]
                      for kind in ("point", "game", "change", "practice", "start")}
        tiebreak = 0.0 if one_server else TIEBREAK
        for i, (p, z, odd, s) in enumerate(self.states[:games]):
            q = p if one_server else 1 - p
            for w, to in enumerate(game[s]):
                if to:
                    self.moves["point"][w, i, at[p, z, odd, to]] = 1
                    continue
                ends = z if stay or not odd else 1 - z
                move = self.moves["game" if ends == z else "change"]
                if tiebreak:
                    move[w, i, at[q, ends, None, 0]] = tiebreak
                if stay:
                    move[w, i, at[q, z, odd, (0, 0)]] = 1 - tiebreak
                elif odd:
                    move[w, i, at[q, ends, 0, (0, 0)]] = (1 - tiebreak) * (1 - SET_OVER)
                    move[w, i, at[q, ends, 1, (0, 0)]] = (1 - tiebreak) * SET_OVER
                else:
                    move[w, i, at[q, ends, 1, (0, 0)]] = 1 - tiebreak
        for i, (p, z, _, k) in enumerate(self.states[games:], games):
            over = TIEBREAK_OVER if k >= 6 else 0.0
            self.moves["point"][:, i, at[p, z, None, k + 1 if k < 23 else 12]] = 1 - over       # serves and ends repeat every 12 points
            for ends in {z} if stay else {0, 1}:                 # the next set can start from either end
                self.moves["change"][:, i, at[1 - p, ends, 1, (0, 0)]] = over / (1 if stay else 2)
        self.moves["start"][:, n:, :n] = LOOSE_OUT * self.love[:n] / self.love[:n].sum()
        for i, (near, z, deuce) in enumerate(loose, n):
            for j, (near2, z2, deuce2) in enumerate(loose, n):
                spot = SAME_SPOT if (near, deuce) == (near2, deuce2) else (1 - SAME_SPOT) / 4
                self.moves["practice"][:, i, j] = (1 - LOOSE_OUT) * spot * (SAME_ENDS if z == z2 else 1 - SAME_ENDS)
        in_play = np.where(self.love, START_AT_LOVE / self.love.sum(), (1 - START_AT_LOVE) / n) * (np.arange(len(self.love)) < n)
        start = np.where(self.swapped, 0.0, (1 - START_LOOSE) * in_play + START_LOOSE / 5 * (np.arange(len(self.love)) >= n))
        self.start = start / start.sum()


class _NoGames:
    """The same for play without games: only who serves, from which side, and whether the players have swapped ends."""

    def __init__(self):
        self.states = [(near, deuce, z) for near in (True, False) for deuce in (True, False) for z in (False, True)]
        self.near_serves, self.deuce, self.swapped = (np.array([s[k] for s in self.states]) for k in range(3))
        self.loose, self.hitting = len(self.states), np.zeros(len(self.states), bool)
        same = self.near_serves[:, None] == self.near_serves
        side = np.where(self.deuce[:, None] != self.deuce, OTHER_SIDE, 1 - OTHER_SIDE)
        ends = np.where(self.swapped[:, None] == self.swapped, SAME_ENDS, 1 - SAME_ENDS)
        self.moves = {"point": np.repeat((np.where(same, SERVES_ON * side, (1 - SERVES_ON) / 2) * ends)[None], 2, axis=0)}
        self.start = np.where(self.swapped, 0, 0.25)


def _ends_sure(r):
    """How sure this reading is who stands at which end"""
    sure = r.get("ends_sure", ENDS)
    return ENDS if pd.isna(sure) else min(sure, ENDS)


def _likelihoods(board, r):
    """(server wins, returner wins, no point) for one reading: how well it fits each state."""
    n = len(board.near_serves)
    fit = np.ones(n)
    if r["near_serves"] is not None:
        fit *= np.where(board.hitting, 0.5, np.where(board.near_serves == r["near_serves"], SERVER, 1 - SERVER))
    if r["deuce"] is not None:
        fit *= np.where(board.hitting, 0.5, np.where(board.deuce == r["deuce"], DEUCE, 1 - DEUCE))
    if r["swapped"] is not None:
        sure = _ends_sure(r)
        fit *= np.where(board.swapped == r["swapped"], sure, 1 - sure)
    if r.get("lined_up") is not None:
        hitting, point = (LINED_UP_HITTING, LINED_UP) if r["lined_up"] else (1 - LINED_UP_HITTING, 1 - LINED_UP)
        fit *= np.where(board.hitting, hitting / point, 1.0)
    called = np.ones(n)                                          # in a tiebreak and before the match nothing is expected
    if r.get("heard") and hasattr(board, "scores"):
        for i, (_, _, odd, score) in enumerate(board.states):
            if odd is not None:
                called[i] = r["heard"].get(score, 1.0)           # at love-all nobody says anything either
    out = []
    for server_won in (True, False):
        if r["near_won"] is None:
            won = np.full(n, 0.5)
        else:
            right = r["sure"]
            near_won = board.near_serves == server_won
            won = np.where(near_won == r["near_won"], right, 1 - right)
            won[board.loose:] = 0.5
        edge = r.get("edge", 0.5)
        out.append(fit * won * (edge if server_won else 1 - edge))
    known = sum(r[k] is not None for k in ("near_serves", "deuce", "swapped", "near_won"))
    return out[0] * called, out[1] * called, np.full(n, 0.5 ** known) * called


def _follow(board, readings):
    """Forward and backward over the readings. -> (log likelihood, one dict per reading)"""
    n, loose = len(board.start), board.loose
    step = sum(m[0] + m[1] for m in board.moves.values()) / 2             # one point, whoever won it
    in_play = np.arange(n) < loose
    fits = [_likelihoods(board, r) for r in readings]
    extra = [r.get("doubt", EXTRA) for r in readings]
    rests = [_rest(r.get("rest")) for r in readings]

    def arrive(after, i):
        """The state before reading i, from the ones after the reading before it by what happened there; one point may have been
        missed in between."""
        seen = sum(x * (rests[i][kind] if i else 1.0) for kind, x in after.items())
        missed = (np.where(in_play, sum(after.values()), 0.0) @ step) * (rests[i]["missed"] if i else 1.0)
        return np.where(in_play, (1 - MISSED) * seen, seen) + MISSED * missed

    ahead, after, total = [], {"point": board.start}, 0.0
    for i, (win, lose, none) in enumerate(fits):
        here = arrive(after, i)
        total += np.log(here.sum())
        here = here / here.sum()
        ahead.append(here)
        after = {kind: (1 - extra[i]) * ((here * win) @ m[0] + (here * lose) @ m[1]) for kind, m in board.moves.items()}
        after["extra"] = extra[i] * here * none
    total += np.log(sum(x.sum() for x in after.values()))

    out, back = [], np.ones(n)                       # back: how well the readings from i + 1 on fit the state before i + 1
    for i in range(len(readings) - 1, -1, -1):
        (win, lose, none), here = fits[i], ahead[i]
        rest = rests[i + 1] if i + 1 < len(readings) else dict.fromkeys(REST, 1.0)
        missed = MISSED * rest["missed"] * np.where(in_play, step @ back, 0.0)
        then = {kind: np.where(in_play, 1 - MISSED, 1.0) * rest[kind] * back + missed for kind in [*board.moves, "extra"]}
        if_won = (1 - extra[i]) * win * sum(m[0] @ then[kind] for kind, m in board.moves.items())
        if_lost = (1 - extra[i]) * lose * sum(m[1] @ then[kind] for kind, m in board.moves.items())
        if_none = extra[i] * none * then["extra"]
        won, lost, no = here * if_won, here * if_lost, here * if_none
        whole = won.sum() + lost.sum() + no.sum()
        state = (won + lost + no) / whole
        won, lost, play = won[:loose], lost[:loose], state[:loose]
        near_serves, swapped = board.near_serves[:loose], board.swapped[:loose]
        games = won.sum() + lost.sum()
        out.append(dict(near_won=(won[near_serves].sum() + lost[~near_serves].sum()) / games if games > 0 else 0.5,
                        no_point=no.sum() / whole, loose=state[loose:].sum(),
                        near_serves=play[near_serves].sum() / max(play.sum(), 1e-12),
                        swapped=play[swapped].sum() / max(play.sum(), 1e-12)))
        back = if_won + if_lost + if_none
        back = back / back.sum()
    return total, out[::-1]


def _rest(seconds):
    """How well a rest this long fits what came before it. No rest known (the first point, a cut in the video) says nothing."""
    if seconds is None or pd.isna(seconds):
        return dict.fromkeys(REST, 1.0)
    return {kind: share[int(np.searchsorted(RESTS_S, seconds))] for kind, share in REST.items()}


NO_GAMES = dict(no_games=True)
FORMATS = [dict(), dict(no_ad=True), dict(stay=True), dict(stay=True, no_ad=True), dict(stay=True, one_server=True), NO_GAMES]
UNUSUAL = dict(no_ad=3.0, stay=6.0, one_server=3.0, no_games=0.0)      # so much better (log) than a normal match it has to fit
MIN_POINTS = 6                        # fewer say nothing about the score
MIN_PRACTICE = 3                      # so many at the start that fit no game are practice
PRACTICE = 0.9                        # ... if the first is this likely to be: real warm-ups came out at 0.99, a badly read first game at 0.6
NO_POINT = 0.7                        # a piece of play more likely than this to be no point is left out
CLEAR = 0.8                           # a winner less likely than this is marked unsure
LEFT_OUT = dict(winner=None, loser=None, reason="between_points", error_type=None, serve_fault=False, unsure=False)
OTHER = {"near": "far", "far": "near"}
_BOARDS = {}


def read(readings):
    """readings: one dict per point in order, near_serves / deuce / swapped / near_won each True, False or None, and sure =
    how likely near_won is right; edge, if not 0.5: the share of points the serving side wins; heard: score_calls.fits.
    -> (one dict per reading: the chance that the near player won, that it was no point, ..., was a score heard before it, and
    do the ends fit the match; the format of play that fits best)"""
    misread = _ends_misread(readings)
    if misread:
        readings = [dict(r, swapped=None) for r in readings]
    seen, fits = _best([dict(r, heard=None) for r in readings]), False
    if any(r.get("heard") for r in readings):
        heard = _best(readings)
        fits = heard[0] - seen[0] > HEARD
        print(f"[score] called scores fit the match by {heard[0] - seen[0]:.1f}{'' if fits else ': left out'}")
        if fits:
            seen = heard
    for f, r in zip(seen[1], readings):
        f["heard"] = bool(fits and score_calls.clear(r.get("heard")))
        f["ends_fit"] = not misread
    return seen[1:]


def _ends_misread(readings):
    """Do the players' ends, as their looks tell them, fit the rest so badly that they are more likely misread all match long?
    One reading of all looks makes them all, so they are right or wrong together."""
    told = [(r["swapped"], _ends_sure(r)) for r in readings if r["swapped"] is not None]
    if not told:
        return False
    readings = [dict(r, heard=None) for r in readings]
    by_chance = np.log(0.5) + sum(np.log(MISREAD_STAY if a[0] == b[0] else 1 - MISREAD_STAY) for a, b in zip(told, told[1:]))
    without = _best([dict(r, swapped=None) for r in readings])[0]
    fitting = _best(readings)[0] - sum(np.log(sure) for _, sure in told)       # 0 for every reading that fits, less for the others
    return bool(without + by_chance + np.log(MISREAD_ENDS / (1 - MISREAD_ENDS)) > fitting)


def _best(readings):
    best = None
    for how in FORMATS:
        k = tuple(how)
        if k not in _BOARDS:
            _BOARDS[k] = _NoGames() if how == NO_GAMES else _Board(**how)
        total, out = _follow(_BOARDS[k], readings)
        total -= sum(UNUSUAL[x] for x in how)
        if best is None or total > best[0]:
            best = (total, out, how)
    return best


def add_readings(events, out, end_swaps=None, fps=config.TRACKER_FRAME_RATE):
    """More columns for the outcome rows of point_rules.decide, the same for all pieces of a point: 'deuce', served from
    the deuce side; 'swapped' and 'ends_sure', the players' ends by their looks (end_swaps: yes or no, or how likely) and how
    sure that is; 'rest', seconds since the point before (nan
    across a cut in the video); 'doubt', how often play that looks like this is no point; 'lined_up', somebody was seen
    lining up to serve; 'heard', the score called before it."""
    hits = events[events.event_type == "hit"].sort_values("frame").drop_duplicates("rally_id").set_index("rally_id")
    deuce = {}
    for point, rows in out[out.point >= 0].groupby("point"):
        serves = [hits.loc[r] for r in rows.rally_id if r in hits.index]
        lined_up = next((s for s in serves if s.get("formation", -1) >= 0), None)
        if lined_up is not None:
            deuce[point] = bool(lined_up.formation_deuce)
        elif serves:
            deuce[point] = bool((serves[0].table_y > config.TABLE_H / 2) == (serves[0].player_side == "near"))
    info = events.groupby("rally_id")[["formation", "cut_before"]].first()
    points = [(p, rows, info.loc[rows.rally_id]) for p, rows in out[out.point >= 0].sort_values("start_frame").groupby("point")]
    rest, doubt, lined_up = {}, {}, {p: (seen.formation >= 0).any() for p, _, seen in points}
    shows = np.mean(list(lined_up.values())) >= LINE_UPS_SHOW if points else True
    for k, (point, rows, seen) in enumerate(points):
        start = rows.start_frame.iloc[0]
        rest[point] = np.nan if seen.cut_before.iloc[0] or not k else (start - points[k - 1][1].end_frame.iloc[-1]) / fps
        doubt[point] = max(EXTRA, DOUBT_NO_REST if rest[point] < NO_REST else 0,
                           0 if lined_up[point] or not shows else DOUBT_NO_LINE_UP)
    for (a, rows, _), (b, after, _) in zip(points, points[1:]):
        if rest[b] <= SOON_S and rows.n_hits.iloc[-1] <= PLAYED_ON and lined_up[b] and rows.server.iloc[-1] == after.server.iloc[-1] \
                and deuce.get(a) == deuce.get(b):
            doubt[a] = max(doubt[a], DOUBT_FAULT if serve_out(events, rows.rally_id.iloc[-1]) else DOUBT_LET)
            doubt[b] = EXTRA
    out = out.assign(deuce=[deuce.get(p) for p in out.point], rest=[rest.get(p, np.nan) for p in out.point],
                     doubt=[doubt.get(p, EXTRA) for p in out.point], lined_up=[lined_up.get(p) or (False if shows else None) for p in out.point])
    if "heard" in events:
        said, told, before = events.groupby("rally_id").heard.first(), {}, -1
        starts = events.groupby("rally_id").frame.min()
        for point, rows, _ in points:
            first = starts[rows.rally_id.iloc[0]]
            told[point] = score_calls.together(said[(starts > before) & (starts <= first)])
            before = starts[rows.rally_id.iloc[-1]]
        out["heard"] = [told.get(p) for p in out.point]
    if end_swaps is not None:
        likely = np.array([float(end_swaps.get(int(r), 0.5)) for r in out.rally_id])
        out["swapped"], out["ends_sure"] = likely > 0.5, np.maximum(likely, 1 - likely)
    return out


def serve_out(events, rally_id):
    """Did the serve that opened this rally land clearly outside the service box?"""
    e = events[events.rally_id == rally_id].sort_values("frame")
    if len(e) < 2 or e.event_type.iloc[1] != "bounce" or e.player_side.iloc[0] not in OTHER:
        return False
    x, y = e.table_x.iloc[1], e.table_y.iloc[1]
    beyond = abs(x - config.TABLE_W / 2) - SERVICE_BOX
    aside = max(SINGLES_LINE - y, y - (config.TABLE_H - SINGLES_LINE))
    return bool(max(beyond, aside) > CLEARLY_OUT)


def correct(out):
    """Correct the outcome rows (with add_readings' columns) by the score: who won, who served, which calls are unsure. New
    columns: chance, how likely the winner is right; swapped, where the outfits said nothing; practice, played before the first
    game; score_heard (if the app listened), the score was called before this point. Calls made by the players (column manual) stay as they are, and count as sure."""
    manual = out["manual"] != "" if "manual" in out else pd.Series(False, index=out.index)
    decided = out[(out.point >= 0) & out.winner.isin(list(OTHER))].groupby("point").tail(1)
    if len(decided) < MIN_POINTS:
        return out
    known = lambda v: None if v is None or pd.isna(v) else bool(v)
    sure = lambda r: r.certainty if pd.notna(getattr(r, "certainty", np.nan)) else UNSURE if r.unsure else SURE
    edge = SERVING_TEAM if config.MATCH_TYPE == "doubles" else 0.5
    readings = [dict(edge=edge, near_serves=r.server == "near" if r.server in OTHER else None, deuce=known(r.deuce),
                     swapped=known(getattr(r, "swapped", None)), ends_sure=getattr(r, "ends_sure", ENDS), near_won=r.winner == "near",
                     lined_up=known(getattr(r, "lined_up", None)), heard=score_calls.fits(getattr(r, "heard", None)),
                     sure=PLAYERS_CALL if manual[r.Index] else sure(r),
                     doubt=EXTRA if manual[r.Index] else getattr(r, "doubt", EXTRA), rest=getattr(r, "rest", np.nan))
                for r in decided.itertuples()]
    found, how = read(readings)
    out = out.assign(chance=np.where(out.unsure, UNSURE, SURE), practice=False)
    may_drop = ("rest" in out) & ~out.point.isin(out.point[manual])      # a report saved without `rest` keeps what it counted
    before = sum(f["loose"] > 0.5 for f in found) if found[0]["loose"] > PRACTICE else 0    # points before the first game
    if before >= MIN_PRACTICE and len(found) - before >= MIN_POINTS:
        out["practice"] = may_drop & (out.start_frame < out.start_frame[out.point == out.point[decided.index[before]]].min())
        out.loc[out.practice, list(LEFT_OUT)] = list(LEFT_OUT.values())
    if any(r["heard"] for r in readings):
        out["score_heard"] = False
        out.loc[decided.index, "score_heard"] = [f["heard"] for f in found]
    changed, dropped = 0, 0
    for last, f in list(zip(decided.index, found))[before:]:
        whole = out.point == out.point[last]
        if f["no_point"] > NO_POINT and may_drop[last]:
            dropped += 1
            out.loc[whole, list(LEFT_OUT)] = list(LEFT_OUT.values())
            continue
        if manual[last]:
            continue
        server = "near" if f["near_serves"] > 0.5 else "far"
        winner = "near" if f["near_won"] > 0.5 else "far"
        out.loc[whole & ~manual, "server"] = server
        if winner != out.winner[last]:            # so the last shot was misread: not a miss but a winner, or the other way round
            changed += 1
            other_way = {"opponent_error": "opponent_no_return", "opponent_no_return": "opponent_error"}
            out.loc[last, ["winner", "loser", "reason", "error_type"]] = [
                winner, OTHER[winner], other_way.get(out.reason[last], out.reason[last]), None]
        missed = bool(out.reason[last] == "opponent_error" and out.n_hits[last] <= 1 and out.loser[last] == server)
        first_fault = (out.reason[whole] == "first_serve_fault").any()
        if missed and not first_fault and not out.serve_fault[last]:       # no double fault: the rally was not seen
            out.loc[last, "reason"], missed = NOT_SEEN, False
        out.loc[last, "serve_fault"] = missed
        out.loc[last, "chance"] = round(max(f["near_won"], 1 - f["near_won"]), 3)
        out.loc[last, "unsure"] = out.chance[last] < CLEAR
    if ("swapped" not in out or not found[0]["ends_fit"]) and np.mean([f["loose"] for f in found]) < 0.5:
        ends = pd.Series([float(f["swapped"] > 0.5) for f in found], index=decided.index)
        out["swapped"] = ends.reindex(out.index).bfill().ffill() == 1       # a point's row is its last one
    print(f"[score] followed the score ({how or 'normal games'}): {changed} of {len(readings)} winners corrected, "
          f"{out.practice.sum()} pieces of practice and {dropped} other pieces of play left out")
    return out
