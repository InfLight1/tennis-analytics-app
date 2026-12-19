"""
extract_raw_ball_detections.py -- run the ball model over the first N
frames of a video with NO tracking/filtering at low confidence, and dump
every detection. Input for offline_eval.py / ball_linker tuning.
Optionally also writes production-style tracked player rows.

Reads sequentially (no cap.set seeking -- see the 2026-09-09 finding that
seeking can return different frames on fast motion).

Usage:
  python extract_raw_ball_detections.py <video> <out_csv> --end-frame 2800 \
      [--imgsz 2560] [--players-out raw_players.csv] [--coord-scale 2.0]
"""

import argparse
import csv
import time

import cv2
from ultralytics import YOLO

import config
import detection
import motion_frames


def read_frames(cap, width, k):
    """(frame, what the ball model sees) per frame: the frame shrunk to `width`, and with k > 0 the motion
    picture of frames n-k, n, n+k (at the ends the nearest frame stands in)."""
    buf, nxt, n, ended = {}, 0, 0, False
    while True:
        while not ended and nxt <= n + k:
            ok, fr = cap.read()
            if not ok:
                ended = True
                break
            if width:
                fr = cv2.resize(fr, (width, int(round(fr.shape[0] * width / fr.shape[1]))), interpolation=cv2.INTER_AREA)
            buf[nxt] = fr
            nxt += 1
        if n not in buf:
            return
        fr = buf[n]
        yield fr, (motion_frames.motion_image(buf[max(0, n - k)], fr, buf[min(nxt - 1, n + k)]) if k else fr)
        buf.pop(n - k, None)   # the next frame needs n + 1 - k onwards
        n += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out_csv")
    ap.add_argument("--end-frame", type=int, default=10**9)
    ap.add_argument("--imgsz", type=int, default=config.INFERENCE_IMGSZ)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--players-out")
    ap.add_argument("--coord-scale", type=float, default=1.0,
                    help="multiply output coordinates (e.g. 2.0 to map a 1080p transcode back to 4K pixel space)")
    ap.add_argument("--half", action="store_true", help="FP16 inference (GPU only)")
    ap.add_argument("--model", default=str(config.BALL_MODEL_PATH), help="ball model weights (default: the live model)")
    ap.add_argument("--far-zoom-matrix", help="image->court matrix (.npy): also run the far-court zoom pass")
    ap.add_argument("--far-zoom-model", help="ball model for the zoom pass (default: the main ball model)")
    ap.add_argument("--width", type=int, help="shrink frames to this width first (1920 = 1080p filming); coordinates stay in the video's own pixels")
    ap.add_argument("--motion", action="store_true", help="motion ball model: feed three moments in one picture (motion_frames.py)")
    ap.add_argument("--far-split", action="store_true",
                    help="inside the far-court box keep only the zoom pass's boxes")
    a = ap.parse_args()
    k = a.coord_scale

    model = YOLO(a.model)
    player_model = tracker = None
    if a.players_out:
        import supervision as sv
        player_model = YOLO(str(config.PLAYER_MODEL_PATH))
        tracker = sv.ByteTrack(
            track_activation_threshold=config.TRACKER_ACTIVATION_THRESHOLD,
            lost_track_buffer=config.PLAYER_TRACKER_LOST_BUFFER,
            minimum_matching_threshold=config.PLAYER_TRACKER_MATCHING_THRESHOLD,
            frame_rate=config.TRACKER_FRAME_RATE,
        )
        pf = open(a.players_out, "w", newline="")
        pw = csv.writer(pf)
        pw.writerow(["frame", "type", "track_id", "pixel_x", "pixel_y", "x1", "y1", "x2", "y2", "confidence"])

    cap = cv2.VideoCapture(a.video)
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    if a.width and a.width != vw:
        k *= vw / a.width
    else:
        a.width = None
    frames = read_frames(cap, a.width, motion_frames.step_of(cap.get(cv2.CAP_PROP_FPS)) if a.motion else 0)
    zoom_box = None
    if a.far_zoom_matrix:
        import numpy as np
        m = np.load(a.far_zoom_matrix)
        if a.width:   # matrix is for the video's own pixels: map it to the shrunk frame
            s = vw / a.width
            m = m @ np.diag([s, s, 1.0])
        zoom_box = detection.far_court_box(m, a.width or vw, int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * (a.width or vw) / vw)))
        print("far-zoom box:", zoom_box)
    zoom_model = YOLO(a.far_zoom_model) if a.far_zoom_model else model
    t0 = time.time()
    with open(a.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "pixel_x", "pixel_y", "x1", "y1", "x2", "y2", "confidence"])
        fn = 0
        for frame, ball_in in frames:
            if fn > a.end_frame:
                break
            r = model(ball_in, conf=a.conf, imgsz=a.imgsz, verbose=False, **detection.fp16_kwargs(a.half))[0]
            found = list(zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()))
            if zoom_box:
                if a.far_split:
                    zx0, zy0, zx1, zy1 = zoom_box
                    found = [(b, c) for b, c in found
                             if not (zx0 <= (b[0] + b[2]) / 2 <= zx1 and zy0 <= (b[1] + b[3]) / 2 <= zy1)]
                found += detection.far_zoom_boxes(zoom_model, ball_in, zoom_box, [b for b, _ in found], a.conf,
                                                  detection.fp16_kwargs(a.half))
            for (x1, y1, x2, y2), c in found:
                x1, y1, x2, y2 = x1 * k, y1 * k, x2 * k, y2 * k
                w.writerow([fn, (x1 + x2) / 2, (y1 + y2) / 2, x1, y1, x2, y2, c])
            if player_model is not None:
                import supervision as sv
                pr = player_model(frame, classes=[0], conf=config.PLAYER_CONF_THRESHOLD,
                                  imgsz=config.INFERENCE_IMGSZ, verbose=False)[0]
                det = tracker.update_with_detections(sv.Detections.from_ultralytics(pr))
                for i, (x1, y1, x2, y2) in enumerate((det.xyxy * k).tolist()):
                    pw.writerow([fn, "player", int(det.tracker_id[i]), (x1 + x2) / 2, (y1 + y2) / 2,
                                 x1, y1, x2, y2, float(det.confidence[i])])
            fn += 1
            if fn % 250 == 0:
                print(f"  {fn} frames, {time.time() - t0:.0f}s", flush=True)
    if a.players_out:
        pf.close()
    print(f"done: {fn} frames -> {a.out_csv}")


if __name__ == "__main__":
    main()
