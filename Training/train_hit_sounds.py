"""Teach the networks of Code/hit_sounds.py what hits and bounces sound like: python Training/train_hit_sounds.py [run folder name]

Nobody labels anything: the examples are the hits and bounces the engine found in tuning matches with sound, in points whose
winner it got right by the on-screen scoreboard (run score_with_pauses.py first). Prints how well each match is heard by
networks trained on the other matches, then trains on all of them. Exam matches are never used.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "Code"), str(ROOT / "Training")]
import camera_steady  # noqa: E402
import hit_sounds  # noqa: E402
import point_finder  # noqa: E402
from video_splits import SCOREBOARD  # noqa: E402

NETS = 4
UNTIL_POINT = {"6yZtZLDnrpA": 91}         # the rest of this match is an exam


def examples(vid, run):
    folder = ROOT / "Training" / "exam_runs" / vid
    video = folder / "video_30fps_1080p.mp4"
    sound = hit_sounds.Sound(video, nets=[])
    if not sound.usable:
        return None
    events, points = (pd.read_csv(folder / run / f"{k}_with_pauses.csv") for k in ("events", "points"))
    fps, seconds = camera_steady.probe(video)
    before = points.time_s.shift(fill_value=0.0)
    right = points.right.astype(bool) & (points.point <= UNTIL_POINT.get(vid, 10 ** 6))
    middle = events.groupby("rally_id").frame.agg(lambda f: (f.min() + f.max()) / 2) / fps
    good = [k for k, t in middle.items() if (right & (before < t) & (t <= points.time_s)).any()]
    cam = point_finder.fit_camera(np.load(folder / "image_to_court_1080p.npy"), point_finder._picture(video, 0.42 * seconds), None)
    return sound.examples(events[events.rally_id.isin(good)], cam, np.arange(int(seconds * fps) + 1) / fps)


def train(parts):
    x, y = (np.concatenate([p[k] for p in parts]) for k in (0, 1))
    nets = []
    for seed in range(NETS):
        rng = np.random.default_rng(seed)
        nets.append(hit_sounds.learn(hit_sounds.new_net(x, rng), x, y, rng, epochs=60, rate=2e-3, decay=0.05))
    return nets


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else "m3_1080"
    vids = [v for v, use in SCOREBOARD.items() if use == "dev"] + list(UNTIL_POINT)
    parts = {v: e for v in vids if (e := examples(v, run)) is not None}
    for v, (x, kind, _, late) in parts.items():
        p = hit_sounds.opinion(train([parts[u] for u in parts if u[:11] != v[:11]]), x)
        heard = ", ".join(f"{name} {hit_sounds.told_apart(p, kind, k, hit_sounds.NOTHING):.2f}" for k, name in enumerate(("near hit", "far hit", "bounce")))
        print(f"{v}: sound {1000 * late:.0f} ms late, told from nothing: {heard}", flush=True)
    hit_sounds.save(train(list(parts.values())))
    print(f"saved {hit_sounds.WEIGHTS} from {len(parts)} matches")


if __name__ == "__main__":
    main()
