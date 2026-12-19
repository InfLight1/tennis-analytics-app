"""Ball accuracy as the app sees it: the model runs on 1 s of video either side of each hand-checked frame
(at 1080p), the app's ball linker turns those boxes into one ball path, and the path's position on the
checked frame is scored. This is the number that matters for points (the linker drops lights, posts and
balls lying still), next to the plain per-frame number from compare_models.py.

Usage: python Training/app_view_eval.py <model.pt> [--exam | --test] [--tag NAME] [--motion]
  --motion: the model reads three moments in one picture (Code/motion_frames.py)
  --test (default): the 3 Roboflow-labeled test videos (fine to tune on)
  --exam: Rudra's exam matches (final check only: never tune on these)
Steps are cached: Training/app_view_cache/windows/<vid>.mp4 (1080p windows, made once) and
Training/app_view_cache/cands/<tag>__<vid>.csv (model boxes). Use a new tag when inputs change.
Videos above 40 fps are sampled at 30 fps around the labeled frame. Frame IDs inside each
window count sampled steps relative to the label, retaining its original frame number.
"""
import argparse, collections, hashlib, json, os, sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Code"))
import auto_label as al  # noqa: E402
import config  # noqa: E402
from motion_frames import motion_image, step_of  # noqa: E402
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


def eval_fps(fps):
    return 30 if fps > 40 else fps


def window_inputs(cap, win, fps, motion):
    """Keep the labeled frame even if conversion would sample the other frame of a pair."""
    center = win["frame"] - win["start"]
    if not 0 <= center < win["n"]:
        raise ValueError(f"Missing labeled frame {win['frame']}")
    rate = eval_fps(fps)
    offsets = {center + round(i * fps / rate): i for i in range(-win["n"], win["n"])}
    frames, ids = [], []
    for j in range(win["n"]):
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Truncated window for frame {win['frame']}")
        if j in offsets:
            frames.append(frame)
            ids.append(win["frame"] + offsets[j])
    step = step_of(rate)
    for i, frame in enumerate(frames):
        if motion:
            frame = motion_image(frames[max(0, i-step)], frame, frames[min(len(frames)-1, i+step)])
        yield ids[i], frame


def _digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _paths(tag, vid):
    base = Path(CACHE) / "cands" / f"{tag}__{vid}"
    return Path(f"{base}.csv"), Path(f"{base}.json")


def cached(tag, vid, meta):
    csv, manifest = _paths(tag, vid)
    if not manifest.exists():
        raise ValueError(f"{tag}/{vid}: unverified old cache. Recompute with a new tag.")
    spec = json.loads(manifest.read_text())
    if spec["version"] != CACHE_VERSION or spec["windows"] != meta:
        raise ValueError(f"{tag}/{vid}: incompatible cached windows")
    return pd.read_csv(csv)


CACHE_VERSION = 2


def detect(model_path, tag, vid, meta, conf=config.BALL_LINK_CONF_MIN,
           imgsz=config.ball_inference_imgsz(al.W), motion=False, batch=4):
    if model_path is None:
        return cached(tag, vid, meta)
    p, manifest = _paths(tag, vid)
    video = Path(CACHE) / "windows" / f"{vid}.mp4"
    spec = dict(version=CACHE_VERSION, weights=_digest(model_path), clip=_digest(video),
                windows=meta, motion=motion, conf=conf, imgsz=imgsz, batch=batch)
    if p.exists():
        if not manifest.exists() or json.loads(manifest.read_text()) != spec:
            raise ValueError(f"{p}: cache inputs differ. Supply a fresh --tag.")
        return pd.read_csv(p)
    from ultralytics import YOLO
    from detection import fp16_kwargs
    precision = fp16_kwargs(True)
    m = YOLO(model_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    rows = []
    try:
        for wi, win in enumerate(meta["windows"]):
            inputs = list(window_inputs(cap, win, meta["fps"], motion))
            for start in range(0, len(inputs), batch):
                ids, images = zip(*inputs[start:start+batch])
                results = m(list(images), conf=conf, imgsz=imgsz, verbose=False, **precision)
                for fn, r in zip(ids, results, strict=True):
                    for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                        rows.append((wi, fn, (x1+x2)/2, (y1+y2)/2, x1, y1, x2, y2, c))
            if (wi+1) % 10 == 0:
                print(f"{tag} {vid} {wi+1}/{len(meta['windows'])} windows", flush=True)
    finally:
        cap.release()
    df = pd.DataFrame(rows, columns=["window", "frame", "pixel_x", "pixel_y", "x1", "y1", "x2", "y2", "confidence"])
    tmp = p.with_suffix(".partial")
    df.to_csv(tmp, index=False)
    manifest.write_text(json.dumps(spec))
    tmp.replace(p)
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
            candidates = c[c["frame"] == fn]
            raw = candidates[candidates["confidence"] >= config.BALL_CONF_THRESHOLD]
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
                correct = hit and any(matches(row["pixel_x"], row["pixel_y"], x) for x in t)
                st[g]["app found"] += correct
                st[g]["wrong selection"] += hit and not correct
                st[g]["candidate"] += any(matches(r.pixel_x, r.pixel_y, x)
                                          for r in candidates.itertuples() for x in t)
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
            print(f"  {g:14} any candidate {s['candidate']}/{s['balls']}, selected wrong location {s['wrong selection']}")
            print(f"  {g:14} app {s['app found']:4}/{s['balls']:<4} ({100*s['app found']/s['balls']:3.0f}%)   per frame {s['frame found']:4} ({100*s['frame found']/s['balls']:3.0f}%)")
        else:
            print(f"  {g:14} app wrong {s['app wrong']:4}/{s['frames']:<4} ({100*s['app wrong']/s['frames']:3.0f}%)   per frame {s['frame wrong']:4} ({100*s['frame wrong']/s['frames']:3.0f}%)")


def load(model_path, exam, tag, motion=False, batch=4):
    truth = load_exam() if exam else load_truth("Training/roboflow_exports/v5")
    by_vid = collections.defaultdict(dict)
    for (vid, fn), t in truth.items():
        by_vid[vid][fn] = t
    cands, fps = {}, {}
    for vid, tv in by_vid.items():
        meta = build_windows(vid, tv)
        assert [w["frame"] for w in meta["windows"]] == sorted(tv), f"{vid}: window index out of date, delete it"
        cands[vid] = detect(model_path, tag, vid, meta, motion=motion, batch=batch)
        fps[vid] = eval_fps(meta["fps"])
    return by_vid, cands, fps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--motion", action="store_true")
    parser.add_argument("--batch", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true")
    mode.add_argument("--exam", action="store_true")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    tag, exam = args.tag, args.exam
    by_vid, cands, fps = load(args.model, exam, tag, motion=args.motion, batch=args.batch)
    for vid in by_vid:
        show(score({vid: by_vid[vid]}, cands, fps), vid)
    show(score(by_vid, cands, fps), f"{tag} on {'exam' if exam else 'test'} videos (1080p, app linker scaled to each video)")


if __name__ == "__main__":
    main()
