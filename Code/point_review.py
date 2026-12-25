"""Apply a player's explicit decisions to a copy of a saved match.

The automatic profile, event CSVs and evaluation inputs are immutable here.
Only a version and per-rally decisions are stored alongside the job ownership.
"""
import hashlib
import json

import pandas as pd

import player_profile
import rally_outcomes
import score_reader
import scoring
from point_rules import NOT_SEEN


class ReviewError(ValueError):
    pass


PLAYERS = player_profile.PLAYERS
ENDINGS = {"net", "wide", "long", "out", "winner", "ace", "double_fault", "first_fault", "no_point", NOT_SEEN}


def source_id(profile):
    basis = profile.get("_review_basis")
    if not basis:
        return None
    serialized = json.dumps(basis, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode()).hexdigest()


def change(profile, edits, rally_id, decision):
    """Return a new edit map. None restores the original automatic call."""
    allowed = {item["rally_id"] for group in profile["review"].values() for item in group}
    if type(rally_id) is not int or rally_id not in allowed:
        raise ReviewError("Choose a clip from this report.")
    key = str(rally_id)
    updated = dict(edits)
    if decision is None:
        if key not in updated:
            raise ReviewError("That clip already has its original call.")
        del updated[key]
        return updated
    if not isinstance(decision, dict) or set(decision) != {"server", "winner", "ending"}:
        raise ReviewError("Choose a server, winner and ending.")
    server, winner, ending = (decision[k] for k in ("server", "winner", "ending"))
    if not isinstance(ending, str) or ending not in ENDINGS:
        raise ReviewError("Choose how the point ended.")
    if ending == "no_point":
        if server is not None or winner is not None:
            raise ReviewError("A discarded clip cannot have a server or winner.")
    elif server not in PLAYERS:
        raise ReviewError("Choose who served.")
    elif ending == "first_fault":
        if winner is not None:
            raise ReviewError("A first fault awards no point.")
    elif winner not in PLAYERS:
        raise ReviewError("Choose who won the point.")
    elif ending == "double_fault" and winner == server:
        raise ReviewError("A double fault awards the point to the receiver.")
    elif ending == "ace" and winner != server:
        raise ReviewError("An unreturned serve awards the point to the server.")
    updated[key] = dict(decision)
    return updated


def project(base, edits, recount=True):
    """Rebuild scores, patterns and timestamps from the same frozen player ends. recount: also when nothing was edited
    but the report was saved before the fix list changed, so fixes compare fairly from match to match."""
    original = {k: v for k, v in base.items() if k != "_review_basis"}
    for player in original.get("players", {}).values():
        for p in player.get("weaknesses", []) + player.get("strengths", []):
            p.setdefault("out_of", player_profile.out_of(p["id"], p.get("kind")))      # reports from before this was saved
    outdated = recount and base.get("_review_basis") and base.get("fixes") != player_profile.FIXES
    if not edits and not outdated:
        return original
    basis = base["_review_basis"]
    near = basis["near"]
    rows = []
    for attempt in basis["attempts"]:
        row = dict(attempt, manual="")
        key = str(row["rally_id"])
        if key in edits:
            edit = edits[key]
            ending = edit["ending"]
            winner = edit["winner"]
            sides = {name: "near" if name == near[key] else "far" for name in PLAYERS}
            loser = next((p for p in PLAYERS if p != winner), None) if winner else None
            reason = {"first_fault": "first_serve_fault", "no_point": "between_points",
                      "winner": "opponent_no_return", "ace": "opponent_no_return",
                      NOT_SEEN: NOT_SEEN}.get(ending, "opponent_error")
            error = "unclassified" if ending == "out" else ending if ending in ("net", "wide", "long") else None
            hitter = row["winner"] if row["reason"] == "opponent_no_return" else row["loser"]
            if "beaten_by" in row and sides.get(winner) != hitter:
                row["beaten_by"] = None          # it describes the last shot the app saw, and that was not the winning one
            row.update(manual=ending, reason=reason, server=sides.get(edit["server"]),
                       winner=sides.get(winner), loser=sides.get(loser), error_type=error,
                       serve_fault=ending in ("first_fault", "double_fault"))
        rows.append(row)
    outcomes = pd.DataFrame(rows)
    if "point" in outcomes:
        # Pieces of play were already put together into points: a reviewed winner replaces that point's own call.
        settled = outcomes.point[(outcomes.manual != "") & outcomes.winner.notna()]
        extra = outcomes.point.isin(settled) & (outcomes.manual == "") & outcomes.winner.notna()
        outcomes.loc[extra, ["winner", "loser"]] = None
        outcomes.loc[extra, "reason"] = "continued"
        if "deuce" in outcomes:          # one corrected call can change what the score says about its neighbours
            outcomes = score_reader.correct(outcomes)
    elif rally_outcomes.TWO_SERVES:
        # A no-point edit on the first fault must not leave a phantom
        # double fault standing. Explicit decisions always take precedence.
        outcomes = rally_outcomes.mark_first_serve_faults(outcomes, fps=basis["fps"])
    swaps = {int(k): v == "player_2" for k, v in near.items()}
    per_point, score = scoring.score_match_near_far(outcomes, swaps)
    tracking = {p: base["players"][p]["stats"] for p in PLAYERS}
    names = {p: base["players"][p]["name"] for p in PLAYERS}
    result = player_profile._summarize(outcomes, per_point, score, tracking, names, basis["fps"])
    result["match"] = {**base["match"], **result["match"]}
    if base["match"].get("partial"):
        result["coverage"]["notes"].insert(0, "Only the readable portion of this recording is included.")
    if edits:
        result["coverage"]["automatic_decided"] = base["coverage"]["points_decided"]
        result["coverage"]["automatic_possible"] = base["coverage"]["possible_points"]
        result["coverage"]["notes"].insert(0, f"This report includes {len(edits)} reviewed clip{'s' if len(edits) != 1 else ''}. "
                                             "Shot tracking and player positions are unchanged.")
    return result
