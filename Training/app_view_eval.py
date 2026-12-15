"""Ball accuracy as the app sees it: the model runs on 1 s of video either side of each hand-checked frame
(at 1080p), the app's ball linker turns those boxes into one ball path, and the path's position on the
checked frame is scored. This is the number that matters for points (the linker drops lights, posts and
balls lying still), next to the plain per-frame number from compare_models.py.

Usage: python Training/app_view_eval.py <model.pt> [--exam | --test] [--tag NAME] [--motion]
  --motion: the model reads three moments in one picture (Code/motion_frames.py)
  --test (default): the 3 Roboflow-labeled test videos (fine to tune on)
  --exam: Rudra's exam matches (final check only: never tune on these)
Steps are cached: Training/app_view_cache/windows/<vid>.mp4 (1080p windows, made once) and
Training/app_view_cache/cands/<tag>__<vid>.csv (model boxes), so linker changes rescore in seconds.
"""
import collections, json, os, sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Code"))
import auto_label as al  # noqa: E402
from compare_models import EXAM_LIGHT, load_exam, video_of  # noqa: E402
from grade_auto_label import load_truth, matches  # noqa: E402

CACHE = "Training/app_view_cache"
SECONDS = 1.0


def light_of(vid):
    return EXAM_LIGHT.get(vid) or ("night" if vid.startswith("VmA") else "day")


def build_windows(vid, frames):
    """1080p copies of the frames around each checked frame, one mp4 per video, plus an index."""
    out, idx_p = f"{CACHE}/windows/{vid}.mp4", f"{CACHE}/windows/{vid}.json"
    if os.path.exists(idx_p):
        return json.load(open(idx_p))
    os.makedirs(f"{CACHE}/windows", exist_ok=True)
    cap = cv2.VideoCapture(video_of(vid))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(round(fps * SECONDS))
    wr = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (al.W, al.H))
    index, pos = [], 0
    for fn in sorted(frames):
        start = max(0, fn - w)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        n = 0
        for f in range(start, fn + w + 1):
            ok, fr = cap.read()
            if not ok:
                break
            if fr.shape[1] != al.W:
                fr = cv2.resize(fr, (al.W, al.H), interpolation=cv2.INTER_AREA if fr.shape[1] > al.W else cv2.INTER_CUBIC)
            if vid not in EXAM_LIGHT:
                fr = al.mask_frame(fr, vid)
            wr.write(fr)
            n += 1
        index.append({"frame": fn, "start": start, "pos": pos, "n": n})
        pos += n
    wr.release()
    meta = {"fps": fps, "windows": index}
    json.dump(meta, open(idx_p, "w"))
    return meta


def detect(model_path, tag, vid, meta, far_model=None, conf=0.15, imgsz=al.IMGSZ, motion=False):
    p = f"{CACHE}/cands/{tag}__{vid}.csv"
    if os.path.exists(p):
        return pd.read_csv(p)
    from ultralytics import YOLO
    m = YOLO(model_path)
    os.makedirs(f"{CACHE}/cands", exist_ok=True)
    cap = cv2.VideoCapture(f"{CACHE}/windows/{vid}.mp4")
    rows, k = [], 0
    from motion_frames import motion_image, step_of
    k = step_of(meta["fps"])
    for wi, win in enumerate(meta["windows"]):
        frs = []
        for j in range(win["n"]):
            ok, fr = cap.read()
            if not ok:
                break
            frs.append(fr)
        for j, fr in enumerate(frs):
            if motion:
                fr = motion_image(frs[max(0, j - k)], fr, frs[min(len(frs) - 1, j + k)])
            r = m(fr, conf=conf, imgsz=imgsz, verbose=False, half=True)[0]
            for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist()):
                rows.append((wi, win["start"] + j, (x1 + x2) / 2, (y1 + y2) / 2, x1, y1, x2, y2, c))
            k += 1
    df = pd.DataFrame(rows, columns=["window", "frame", "pixel_x", "pixel_y", "x1", "y1", "x2", "y2", "confidence"])
    df.to_csv(p, index=False)
    return df


def link_scaled(cands, fps, frame_w=al.W, **over):
    """The app's linker (pixel settings scale to the frame width inside it) with its frame-count and per-frame
    speed settings scaled from the 30 fps footage they were tuned on to this video's frame rate."""
    import ball_linker, config
    st = fps / 30
    kw = dict(
        static_window=max(3, round(config.BALL_LINK_STATIC_WINDOW * st)),
        static_min_hits=max(3, round(config.BALL_LINK_STATIC_MIN_HITS * st)),
        max_gap=max(4, round(config.BALL_LINK_MAX_GAP_FRAMES * st)),
        max_step_px=config.BALL_LINK_MAX_STEP_PX / st,
        min_track_points=max(3, round(config.BALL_LINK_MIN_TRACK_POINTS * st)),
        min_median_speed=config.BALL_LINK_MIN_MEDIAN_SPEED_PX / st,
        frame_w=frame_w,
    )
    # settings the linker reads from config directly
    cfg = dict(BALL_LINK_FAST_SEGMENT_PX=config.BALL_LINK_FAST_SEGMENT_PX / st,
               BALL_LINK_LOCAL_SLOW_PX=config.BALL_LINK_LOCAL_SLOW_PX / st,
               BALL_LINK_LOCAL_WINDOW=max(2, round(config.BALL_LINK_LOCAL_WINDOW * st)),
               BALL_LINK_DEAD_AFTER_FRAMES=round(config.BALL_LINK_DEAD_AFTER_FRAMES * st))
    for k in list(over):
        if k.isupper():
            cfg[k] = over.pop(k)
    kw.update(over)
    import contextlib, io
    old = {k: getattr(config, k) for k in cfg}
    try:
        for k, v in cfg.items():
            setattr(config, k, v)
        with contextlib.redirect_stdout(io.StringIO()):
            return ball_linker.link_ball_detections(cands, int(cands["frame"].max()) + 2 if len(cands) else 1, **kw)
    finally:
        for k, v in old.items():
            setattr(config, k, v)


def filled(rows, fps):
    """{frame: position} after the app's gap filling (transform.py: short gaps with a ball both sides)."""
    import config, transform
    df = pd.DataFrame(rows)
    lim = round(config.INTERPOLATION_LIMIT * fps / 30)
    x, _, _ = transform._interpolate_short_gaps(df["pixel_x"].astype(float), lim)
    y, _, _ = transform._interpolate_short_gaps(df["pixel_y"].astype(float), lim)
    return {i: ({"pixel_x": float(a), "pixel_y": float(b)} if a == a else {"pixel_x": None}) for i, (a, b) in enumerate(zip(x, y))}


def score(truth_by_vid, cands_by_vid, fps_by_vid, **over):
    st = collections.defaultdict(collections.Counter)
    for vid, truth in truth_by_vid.items():
        c_all, fps = cands_by_vid[vid], fps_by_vid[vid]
        light = light_of(vid)
        for wi, (fn, t) in enumerate(sorted(truth.items())):
            c = c_all[c_all["window"] == wi]
            raw = c[(c["frame"] == fn) & (c["confidence"] >= 0.3)]
            if len(c):
                c = c.assign(frame=c["frame"] - c["frame"].min())
                off = int(fn - c_all[c_all["window"] == wi]["frame"].min())
                rows = link_scaled(c, fps, **over)
                row = filled(rows, fps).get(off, {"pixel_x": None})
            else:
                row = {"pixel_x": None}
            hit = row["pixel_x"] is not None
            g = f"{light} ball" if t else f"{light} no ball"
            if t:
                st[g]["balls"] += 1
                st[g]["app found"] += hit and any(matches(row["pixel_x"], row["pixel_y"], x) for x in t)
                if len(raw):
                    top = raw.loc[raw["confidence"].idxmax()]
                    st[g]["frame found"] += any(matches(top["pixel_x"], top["pixel_y"], x) for x in t)
            else:
                st[g]["frames"] += 1
                st[g]["app wrong"] += hit
                st[g]["frame wrong"] += bool(len(raw))
    return st


def show(st, title):
    print(title)
    for g in sorted(st):
        s = st[g]
        if "balls" in s:
            print(f"  {g:14} app {s['app found']:4}/{s['balls']:<4} ({100*s['app found']/s['balls']:3.0f}%)   per frame {s['frame found']:4} ({100*s['frame found']/s['balls']:3.0f}%)")
        else:
            print(f"  {g:14} app wrong {s['app wrong']:4}/{s['frames']:<4} ({100*s['app wrong']/s['frames']:3.0f}%)   per frame {s['frame wrong']:4} ({100*s['frame wrong']/s['frames']:3.0f}%)")


def load(model_path, exam, tag, motion=False):
    truth = load_exam() if exam else load_truth("Training/roboflow_exports/v5")
    by_vid = collections.defaultdict(dict)
    for (vid, fn), t in truth.items():
        by_vid[vid][fn] = t
    cands, fps = {}, {}
    for vid, tv in by_vid.items():
        meta = build_windows(vid, tv)
        assert [w["frame"] for w in meta["windows"]] == sorted(tv), f"{vid}: window index out of date, delete it"
        cands[vid] = detect(model_path, tag, vid, meta, motion=motion)
        fps[vid] = meta["fps"]
    return by_vid, cands, fps


def main():
    model = sys.argv[1]
    exam = "--exam" in sys.argv
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else os.path.splitext(os.path.basename(model))[0]
    by_vid, cands, fps = load(model, exam, tag, motion="--motion" in sys.argv)
    show(score(by_vid, cands, fps), f"{tag} on {'exam' if exam else 'test'} videos (1080p, app linker scaled to each video)")


if __name__ == "__main__":
    main()
