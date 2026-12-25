"""Follow the score through a match, and use it to correct single points.

A tennis game limits who can have won each point: the serve only changes hands when somebody has won the game, the first
point is served from the deuce side and the next from the other, and the players change ends after the odd games. The app
reads each of those a little wrongly now and then, but one wrong reading rarely fits the score. This goes through every
possible course of the match and weighs it against all readings together (a hidden Markov model over the scoreboard).

A point the app missed and a rally that was no point both cost something but are allowed. A tiebreak has its own order of
serves and ends, but anybody can win its points, so their winners stay as they were read. Stretches without games (warm-up,
drills) are left alone.
"""
import numpy as np
import pandas as pd

import config
from point_rules import NOT_SEEN

# How often a reading is right, counted on the tuning matches.
SURE, UNSURE = 0.89, 0.62             # the winner, for calls that are not / are marked unsure
PLAYERS_CALL = 0.99                   # the winner, set by the players in the report
SERVER, DEUCE, ENDS = 0.95, 0.90, 0.98
MISSED, EXTRA = 0.04, 0.03            # points the app never saw; rallies that were not a point
SET_OVER = 0.10                       # a set may end after an odd number of games: the count starts again
LOOSE_IN, LOOSE_OUT = 0.002, 0.02     # going into and out of a stretch without games
START_AT_LOVE = 0.7                   # the video starts with a new game
TIEBREAK = 0.03                       # a tiebreak follows this game (after 6-6, or instead of a last set)
TIEBREAK_OVER = 0.15                  # ... and is over after this point, from the 7th on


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
    served first, whether the ends were swapped at its start, None, and the points played. The last state is 'no games'."""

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
        self.near_serves = np.array([p == z for p, z, _ in now] + [False])
        self.swapped = np.array([z == 1 for _, z, _ in now] + [False])
        self.deuce = np.array([k % 2 == 0 for _, _, k in now] + [False])
        self.love = np.array([s == (0, 0) for _, _, _, s in self.states] + [False])
        self.move = np.zeros((2, n + 1, n + 1))                  # [server won, returner won]
        tiebreak = 0.0 if one_server else TIEBREAK
        for i, (p, z, odd, s) in enumerate(self.states[:games]):
            q = p if one_server else 1 - p
            for w, to in enumerate(game[s]):
                if to:
                    self.move[w, i, at[p, z, odd, to]] = 1
                    continue
                ends = z if stay or not odd else 1 - z
                if tiebreak:
                    self.move[w, i, at[q, ends, None, 0]] = tiebreak
                if stay:
                    self.move[w, i, at[q, z, odd, (0, 0)]] = 1 - tiebreak
                elif odd:
                    self.move[w, i, at[q, ends, 0, (0, 0)]] = (1 - tiebreak) * (1 - SET_OVER)
                    self.move[w, i, at[q, ends, 1, (0, 0)]] = (1 - tiebreak) * SET_OVER
                else:
                    self.move[w, i, at[q, ends, 1, (0, 0)]] = 1 - tiebreak
        for i, (p, z, _, k) in enumerate(self.states[games:], games):
            over = TIEBREAK_OVER if k >= 6 else 0.0
            self.move[:, i, at[p, z, None, k + 1 if k < 23 else 12]] = 1 - over       # serves and ends repeat every 12 points
            for ends in {z} if stay else {0, 1}:                 # the next set can start from either end
                self.move[:, i, at[1 - p, ends, 1, (0, 0)]] = over / (1 if stay else 2)
        self.move[:, :n] *= 1 - LOOSE_IN
        self.move[:, :n, n] = LOOSE_IN
        self.move[:, n, :n] = LOOSE_OUT * self.love[:n] / self.love[:n].sum()
        self.move[:, n, n] = 1 - LOOSE_OUT
        self.loose = n


def _likelihoods(board, r):
    """(server wins, returner wins, no point) for one reading: how well it fits each state."""
    n = board.loose + 1
    fit = np.ones(n)

    def weigh(seen, state, right, without_games=0.5):
        if seen is not None:
            fit[:-1] *= np.where(state[:-1] == seen, right, 1 - right)
            fit[-1] *= without_games

    weigh(r["near_serves"], board.near_serves, SERVER)
    weigh(r["deuce"], board.deuce, DEUCE)
    # where nobody changes ends, staying put is no sign of games
    weigh(r["swapped"], board.swapped, ENDS, 0.5 if not board.stay else 1 - ENDS if r["swapped"] else ENDS)
    out = []
    for server_won in (True, False):
        if r["near_won"] is None:
            won = np.full(n, 0.5)
        else:
            right = r["sure"]
            near_won = board.near_serves == server_won
            won = np.where(near_won == r["near_won"], right, 1 - right)
            won[-1] = 0.5
        out.append(fit * won * 0.5)
    known = sum(r[k] is not None for k in ("near_serves", "deuce", "swapped", "near_won"))
    return out[0], out[1], np.full(n, 0.5 ** known)


def _follow(board, readings):
    """Forward and backward over the readings. -> (log likelihood, one dict per reading)"""
    n = board.loose + 1
    step = board.move[0] + board.move[1]
    skip = np.eye(n) * (1 - MISSED) + 0.5 * MISSED * step
    skip[-1] = np.eye(n)[-1]
    start = np.where(board.swapped, 0.0, np.where(board.love, START_AT_LOVE / board.love.sum(), (1 - START_AT_LOVE) / n))
    fits = [_likelihoods(board, r) for r in readings]
    ahead, total = [start / start.sum()], 0.0
    for win, lose, none in fits:
        here = ahead[-1] @ skip
        a = (1 - EXTRA) * ((here * win) @ board.move[0] + (here * lose) @ board.move[1]) + EXTRA * here * none
        total += np.log(a.sum())
        ahead.append(a / a.sum())
    back = np.ones(n)
    out = []
    for i in range(len(readings) - 1, -1, -1):
        win, lose, none = fits[i]
        here = ahead[i] @ skip
        won = (1 - EXTRA) * here * win * (board.move[0] @ back)
        lost = (1 - EXTRA) * here * lose * (board.move[1] @ back)
        no = EXTRA * here * none * back
        whole = won.sum() + lost.sum() + no.sum()
        state = (won + lost + no) / whole
        near = won[board.near_serves].sum() + lost[~board.near_serves].sum()
        games = won[:-1].sum() + lost[:-1].sum()
        near_games = near - lost[-1]
        out.append(dict(near_won=near_games / games if games > 0 else 0.5, no_point=no.sum() / whole, loose=state[-1],
                        near_serves=state[:-1][board.near_serves[:-1]].sum() / max(state[:-1].sum(), 1e-12),
                        swapped=state[:-1][board.swapped[:-1]].sum() / max(state[:-1].sum(), 1e-12),
                        score=board.states[int(state[:-1].argmax())][3]))    # just a number in a tiebreak
        b = (1 - EXTRA) * (win * (board.move[0] @ back) + lose * (board.move[1] @ back)) + EXTRA * none * back
        back = skip @ b
        back /= back.sum()
    return total, out[::-1]


FORMATS = [dict(), dict(no_ad=True), dict(stay=True), dict(stay=True, no_ad=True), dict(stay=True, one_server=True)]
UNUSUAL = 3.0                         # another format has to fit this much better (log) than a normal match
MIN_POINTS = 6                        # fewer say nothing about the score
CLEAR = 0.8                           # a winner less likely than this is marked unsure
OTHER = {"near": "far", "far": "near"}
_BOARDS = {}


def read(readings):
    """readings: one dict per point in order, near_serves / deuce / swapped / near_won each True, False or None, and sure =
    how likely near_won is right. -> (one dict per reading: the chance that the near player won, that it was no point, ...,
    score = (server's, returner's points) before it, the format of play that fits best)"""
    best = None
    for k, how in enumerate(FORMATS):
        if k not in _BOARDS:
            _BOARDS[k] = _Board(**how)
        total, out = _follow(_BOARDS[k], readings)
        total -= UNUSUAL if k else 0.0
        if best is None or total > best[0]:
            best = (total, out, how)
    return best[1], best[2]


def add_readings(events, out, end_swaps=None):
    """Two more columns for the outcome rows of point_rules.decide, the same for all pieces of a point: 'deuce', served from
    the deuce side, and 'swapped', the players' ends by their outfits (end_swaps)."""
    hits = events[events.event_type == "hit"].sort_values("frame").drop_duplicates("rally_id").set_index("rally_id")
    deuce = {}
    for point, rows in out[out.point >= 0].groupby("point"):
        serves = [hits.loc[r] for r in rows.rally_id if r in hits.index]
        lined_up = next((s for s in serves if s.get("formation", -1) >= 0), None)
        if lined_up is not None:
            deuce[point] = bool(lined_up.formation_deuce)
        elif serves:
            deuce[point] = bool((serves[0].table_y > config.TABLE_H / 2) == (serves[0].player_side == "near"))
    out = out.assign(deuce=[deuce.get(p) for p in out.point])
    if end_swaps is not None:
        out["swapped"] = [bool(end_swaps.get(int(r), False)) for r in out.rally_id]
    return out


def correct(out):
    """Correct the outcome rows (with add_readings' columns) by the score: who won, who served, which calls are unsure. New
    columns: chance, how likely the winner is right; server_points and returner_points, the score before the point; tiebreak,
    whether it is part of one; no_ad, whether the point after deuce decides the game; swapped, where the outfits said nothing. Calls made by the players
    (column manual) stay as they are, and count as sure."""
    manual = out["manual"] != "" if "manual" in out else pd.Series(False, index=out.index)
    decided = out[(out.point >= 0) & out.winner.isin(list(OTHER))].groupby("point").tail(1)
    if len(decided) < MIN_POINTS:
        return out
    known = lambda v: None if v is None or pd.isna(v) else bool(v)
    readings = [dict(near_serves=r.server == "near" if r.server in OTHER else None, deuce=known(r.deuce),
                     swapped=known(getattr(r, "swapped", None)), near_won=r.winner == "near",
                     sure=PLAYERS_CALL if manual[r.Index] else UNSURE if r.unsure else SURE) for r in decided.itertuples()]
    found, how = read(readings)
    out = out.assign(chance=np.where(out.unsure, UNSURE, SURE), server_points=np.nan, returner_points=np.nan,
                     tiebreak=False, no_ad=bool(how.get("no_ad")))
    changed = 0
    for last, f in zip(decided.index, found):
        if f["loose"] > 0.5:                      # no games here: nothing to correct with
            continue
        server = "near" if f["near_serves"] > 0.5 else "far"
        if not isinstance(f["score"], tuple):
            out.loc[last, "tiebreak"] = True
        elif not (manual[last] and out.server[last] != server):
            out.loc[last, ["server_points", "returner_points"]] = f["score"]
        if manual[last]:
            continue
        winner = "near" if f["near_won"] > 0.5 else "far"
        out.loc[(out.point == out.point[last]) & ~manual, "server"] = server
        if winner != out.winner[last]:            # so the last shot was misread: not a miss but a winner, or the other way round
            changed += 1
            other_way = {"opponent_error": "opponent_no_return", "opponent_no_return": "opponent_error"}
            out.loc[last, ["winner", "loser", "reason", "error_type"]] = [
                winner, OTHER[winner], other_way.get(out.reason[last], out.reason[last]), None]
        missed = bool(out.reason[last] == "opponent_error" and out.n_hits[last] <= 1 and out.loser[last] == server)
        first_fault = (out.reason[out.point == out.point[last]] == "first_serve_fault").any()
        if missed and not first_fault and not out.serve_fault[last]:       # no double fault: the rally was not seen
            out.loc[last, "reason"], missed = NOT_SEEN, False
        out.loc[last, "serve_fault"] = missed
        out.loc[last, "chance"] = round(max(f["near_won"], 1 - f["near_won"]), 3)
        out.loc[last, "unsure"] = out.chance[last] < CLEAR
    if "swapped" not in out and np.mean([f["loose"] for f in found]) < 0.5:
        ends = pd.Series([float(f["swapped"] > 0.5) for f in found], index=decided.index)
        out["swapped"] = ends.reindex(out.index).bfill().ffill() == 1       # a point's row is its last one
    print(f"[score] followed the score ({how or 'normal games'}): {changed} of {len(readings)} winners corrected")
    return out
