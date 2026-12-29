"""The calls in player terms: which player is at which end, who served and who won each point.

The running score of games and sets is not kept: one misread point shifts everything after it, and on the tuning matches the
count of games was right for only one point in three (Dec 26).
"""
import pandas as pd

PLAYERS = ("player_1", "player_2")               # player_1 starts at the near end


def in_player_terms(table, labels, cols):
    """near/far -> player_1/player_2 in these columns. labels: {rally_id: {"near": player, "far": player}}."""
    table = table.copy()
    for c in cols:
        table[c] = [labels.get(rid, {}).get(v, v) for rid, v in zip(table["rally_id"], table[c])]
    return table


def by_player(outcomes_df, end_swaps=None):
    """One row per rally: near_player, far_player, server and point_winner (None without a call).
    end_swaps: optional {rally_id: player_1_is_at_far_end} from player_appearance.rally_end_swaps (the outfits). Without it
    the ends come from the column 'swapped' (score_reader); without that the players never change ends."""
    if end_swaps is None:
        end_swaps = dict(zip(outcomes_df.rally_id.astype(int), outcomes_df.swapped)) if "swapped" in outcomes_df else {}
    rows = []
    for r in outcomes_df.sort_values("rally_id").itertuples():
        near, far = PLAYERS[::-1] if end_swaps.get(int(r.rally_id), False) else PLAYERS
        player = {"near": near, "far": far}
        called = {r.winner, r.loser} == {"near", "far"}
        rows.append(dict(rally_id=r.rally_id, near_player=near, far_player=far, server=player.get(r.server),
                         point_winner=player[r.winner] if called else None))
    return pd.DataFrame(rows, columns=["rally_id", "near_player", "far_player", "server", "point_winner"])
