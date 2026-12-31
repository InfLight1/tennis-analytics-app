"""Grow the trees of Code/call_certainty.py from call_certainty_calls.csv: one row per call on a tuning match with a scoreboard,
with its signs and whether it was right. What point_watcher saw comes from networks that never saw that match
(train_point_watcher.py watch). Run after the signs or the way a rally's end is read have changed (then the table has to be
collected again too). Needs scikit-learn, which the app does not.

    python Training/fit_call_certainty.py            leave one match out, then write Code/call_certainty.npz
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code"))
import call_certainty  # noqa: E402

CALLS = Path(__file__).with_name("call_certainty_calls.csv")
TREES, SMALLEST_LEAF, SIGNS_PER_SPLIT = 200, 8, 0.3


def grow(calls):
    """The arrays of call_certainty.npz. Every call counts twice, once as if nobody had watched: the app must do without too."""
    calls = pd.concat([calls, calls.assign(**dict.fromkeys(call_certainty.SEEN_BY_WATCHER, 0.0))])
    forest = RandomForestClassifier(TREES, min_samples_leaf=SMALLEST_LEAF, max_features=SIGNS_PER_SPLIT, random_state=0, n_jobs=4)
    forest.fit(calls[call_certainty.SIGNS].to_numpy(np.float32), calls.right.to_numpy(int))
    trees = [t.tree_ for t in forest.estimators_]
    roots = np.cumsum([0] + [t.node_count for t in trees[:-1]])
    child = lambda t, side, root: np.where(side >= 0, side + root, -1)
    return dict(signs=np.array(call_certainty.SIGNS), roots=roots.astype(np.int32),
                sign=np.concatenate([t.feature for t in trees]).astype(np.int16),
                split=np.concatenate([t.threshold for t in trees]).astype(np.float32),
                left=np.concatenate([child(t, t.children_left, r) for t, r in zip(trees, roots)]).astype(np.int32),
                right=np.concatenate([child(t, t.children_right, r) for t, r in zip(trees, roots)]).astype(np.int32),
                share=np.concatenate([t.value[:, 0, 1] / t.value[:, 0].sum(1) for t in trees]).astype(np.float32))


def use(trees):
    call_certainty._forest = lambda: tuple(trees[k] for k in ("roots", "sign", "split", "left", "right", "share"))


def main():
    calls = pd.read_csv(CALLS)
    match = calls.match.str.replace(r"_s\d$", "", regex=True)          # three videos of one match
    chance = np.zeros(len(calls))
    for m in match.unique():
        use(grow(calls[match != m]))
        chance[match == m] = call_certainty.chance(calls.loc[match == m, call_certainty.SIGNS])
    right = calls.right.to_numpy(bool)
    print(f"{len(calls)} calls of {match.nunique()} matches, {right.mean():.1%} right; each match judged by trees that never saw it:")
    for low, high in ((0, 0.5), (0.5, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)):
        k = (chance >= low) & (chance < high)
        print(f"  certainty {low:.1f}-{min(high, 1):.1f}: {k.sum():4d} calls, {right[k].mean():.1%} right")
    trees = grow(calls)
    np.savez_compressed(call_certainty.TREES, **trees)
    print(f"wrote {call_certainty.TREES.name}: {TREES} trees, {len(trees['sign'])} nodes, {call_certainty.TREES.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
