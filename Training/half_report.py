"""Near vs far court: how often the model alone and the auto-labeler get the hand-labeled ball.
Usage: python Training/half_report.py [grade json]"""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import auto_label as al
from grade_auto_label import matches

courts = json.load(open(os.path.join(al.CACHE, "courts.json")))


def half(vid, x, y):
    Hinv = np.linalg.inv(np.asarray(courts[vid]["H"]))
    p = Hinv @ np.array([x, y, 1.0])
    return "far" if p[2] <= 0 or p[0] / p[2] > 1188.5 else "near"


def main():
    rows = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "Training/auto_label_grade.json"))
    caches = {v: json.load(open(os.path.join(al.CACHE, f"{v}.json"))) for v in {r["vid"] for r in rows}}
    fps = {v: c["fps"] for v, c in caches.items()}
    st = {}
    empty = dict(n=0, wrong=0)
    for r in rows:
        if not r["truth"]:
            empty["n"] += 1
            res = r["result"]
            if res.get("box") and (al.is_sure(res, fps[r["vid"]]) or res.get("fill_sure")):
                empty["wrong"] += 1
            continue
        g = ("night " if r["vid"].startswith("VmA") else "day ") + half(r["vid"], *r["truth"][0][:2])
        s = st.setdefault(g, dict(n=0, model=0, sure=0, sure_right=0, any=0, any_right=0, missed=0, missed_got=0))
        s["n"] += 1
        d0 = [d for d in caches[r["vid"]]["frames"][str(r["frame"])].get("0", []) if d[4] >= 0.3]
        found = bool(d0) and any(matches(*max(d0, key=lambda d: d[4])[:2], t) for t in r["truth"])
        s["model"] += found
        s["missed"] += not found
        res = r["result"]
        if res.get("box"):
            ok = any(matches(res["box"][0], res["box"][1], t) for t in r["truth"])
            s["any"] += 1; s["any_right"] += ok
            if al.is_sure(res, fps[r["vid"]]) or res.get("fill_sure"):
                s["sure"] += 1; s["sure_right"] += ok
                if not found and ok:
                    s["missed_got"] += 1
    print(f"{'group':12} {'balls':>5} {'model alone':>12} {'sure labels':>12} {'right':>6} {'model-missed balls now labelled':>32}")
    print(f"no-ball frames: {empty['n']}, a sure label wrongly put on {empty['wrong']}")
    for g in sorted(st):
        s = st[g]
        print(f"{g:12} {s['n']:>5} {s['model']:>7} ({100*s['model']/s['n']:3.0f}%) {s['sure']:>6} ({100*s['sure']/s['n']:3.0f}%) {s['sure_right']:>6} {s['missed_got']:>20} of {s['missed']}")


if __name__ == "__main__":
    main()
