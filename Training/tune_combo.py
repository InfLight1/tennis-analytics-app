"""Ball found vs wrong boxes on the test videos for one model or two models' boxes pooled (v1+m2), across
ball-linker settings. Uses the cached boxes from app_view_eval.py --test. Tune here, never on the exam.
Usage: python Training/tune_combo.py <tag>[+<tag2>] [--exam <conf_min> <min_track_points> <max_gap>]
  --exam: score one chosen setting on the exam once (final check, no tuning)."""
import itertools, os, sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import app_view_eval as e  # noqa: E402
from compare_models import load_exam  # noqa: E402
from grade_auto_label import load_truth  # noqa: E402

GRID = {"conf_min": [0.1, 0.15, 0.25, 0.35], "min_track_points": [3, 4, 6], "max_gap": [4, 8, 12]}


def pooled(tags, vid, meta):
    return pd.concat([e.cached(t, vid, meta) for t in tags], ignore_index=True)


def totals(st):
    f = sum(st[g]["app found"] for g in st); b = sum(st[g]["balls"] for g in st)
    w = sum(st[g]["app wrong"] for g in st); n = sum(st[g]["frames"] for g in st)
    return f / b, w / n


def main():
    tags = sys.argv[1].split("+")
    exam = "--exam" in sys.argv
    truth = {}
    for (v, fn), t in (load_exam() if exam else load_truth("Training/roboflow_exports/v5")).items():
        truth.setdefault(v, {})[fn] = t
    meta = {v: e.build_windows(v, truth[v]) for v in truth}
    cands = {v: pooled(tags, v, meta[v]) for v in truth}
    fps = {v: e.eval_fps(meta[v]["fps"]) for v in truth}
    if exam:
        i = sys.argv.index("--exam")
        kw = dict(zip(GRID, [float(sys.argv[i + 1]), int(sys.argv[i + 2]), int(sys.argv[i + 3])]))
        e.show(e.score(truth, cands, fps, **kw), f"{sys.argv[1]} on exam videos {kw}")
        return
    res = []
    for vals in itertools.product(*GRID.values()):
        kw = dict(zip(GRID, vals))
        f, w = totals(e.score(truth, cands, fps, **kw))
        res.append((f - w, f, w, kw))
        print(f"found {100 * f:4.1f}%  wrong {100 * w:4.1f}%  {kw}", flush=True)
    res.sort(key=lambda r: -r[0])
    for r in res[:3]:
        print(f"best: found {100 * r[1]:.1f}%  wrong {100 * r[2]:.1f}%  {r[3]}")


if __name__ == "__main__":
    main()
