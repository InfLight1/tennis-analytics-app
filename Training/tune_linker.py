"""Try ball-linker settings on the cached test-video boxes (app_view_eval.py --test must have run for the tag).
Tune here, never on the exam. Usage: python Training/tune_linker.py <tag> [motion]"""
import itertools, json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import app_view_eval as e
from grade_auto_label import load_truth

def main():
    tag = sys.argv[1]
    truth = load_truth("Training/roboflow_exports/v5")
    by_vid = {}
    for (v, fn), t in truth.items():
        by_vid.setdefault(v, {})[fn] = t
    import pandas as pd
    cands = {v: pd.read_csv(f"{e.CACHE}/cands/{tag}__{v}.csv") for v in by_vid}
    fps = {v: json.load(open(f"{e.CACHE}/windows/{v}.json"))["fps"] for v in by_vid}
    grid = {"conf_min": [0.1, 0.15, 0.25], "min_track_points": [3, 4, 6], "max_gap": [4, 8, 12]}
    res = []
    for vals in itertools.product(*grid.values()):
        kw = dict(zip(grid, vals))
        st = e.score(by_vid, cands, fps, **kw)
        f = sum(st[g]["app found"] for g in st if "balls" in st[g]); b = sum(st[g]["balls"] for g in st if "balls" in st[g])
        w = sum(st[g]["app wrong"] for g in st if "frames" in st[g]); n = sum(st[g]["frames"] for g in st if "frames" in st[g])
        res.append((f / b - w / n, f / b, w / n, kw))
        print(f"found {100*f/b:4.1f}%  wrong {100*w/n:4.1f}%  {kw}", flush=True)
    res.sort(key=lambda r: -r[0])
    print("best:", res[:3])

if __name__ == "__main__":
    main()
