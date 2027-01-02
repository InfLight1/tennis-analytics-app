"""Run one exam match through the app's whole chain on this laptop, the way an upload goes through it.

Steps (all into Training/exam_runs/<vid>/<tag>/): 60/50 fps videos are rewritten at 30/25 fps the way the app
does it, the court comes from the hand-checked fit in courts.json (an app user taps or confirms the
court the same way), the ball and player models run on every frame (extract_raw_ball_detections.py), then
offline_full_report.py runs linker -> points -> report. Score with Code/score_test_set.py once the answer key
from point_labeler.py is done.

Usage: python Training/run_exam_match.py <vid> [--weights best.pt] [--tag v1] [--motion] [--height 1080]
  --camera  follow the camera and correct for a bumped or swaying phone (Code/camera_steady.py)
  --height  scale the video to this height first (one set resolution for every upload); default keeps it
"""
import argparse, glob, json, os, subprocess, sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Code"))
sys.path.insert(0, str(ROOT / "Training"))
import config  # noqa: E402
import frame_copies  # noqa: E402
import main_view  # noqa: E402
from video_splits import EXAM_LIGHT, SCOREBOARD, SECOND_HALVES, UNCUT  # noqa: E402

DOUBLES = {"mzwn-XM7fS8", "6yZtZLDnrpA", "lTyVR5LnRr8", "y5mLcMDKhA", "JjTnY3O61Jw", "5fTw6ytQS60", "bls_gnuo6bQ",
           "Nt-0qipdSfk", "7xlUkHCd-gU", "aICPp4iQeTY", "XD7pOGqj5AI", "lUI09mQGEdA", "5lNqTW9qFqs", "JReOUveKesY", "TCiGekz3NIA", "vYhlvjCenpM", "zTlspiz7vRg", "vwCpyqR7FtY",
           "f-p4e0gFAbc", "RjArlX0clok", "YSJCoAgrVcQ", "va15GyyLm7s", "VD2lGVUdaoA", "0u5BRSudJtI", "alF6O0f2bQQ", "faUO_tKt0-Y",
           "REWcyfgALq8", "B0oW0iWp_3M"}
DOUBLES |= {f"{vid}_s2" for vid in SECOND_HALVES if vid in DOUBLES}
# Graphics an uploader added, which no phone recording has: black borders to crop (w:h:x:y in the file's own pixels)
# and panels to gray out (x, y, w, h at 1920x1080), such as a small court map whose moving dots look like balls.
MAP_AND_SCORE = [(0, 0, 600, 190), (1625, 0, 295, 475)]
EDITED = {"lTyVR5LnRr8": (None, MAP_AND_SCORE), "JjTnY3O61Jw": (None, MAP_AND_SCORE), "5fTw6ytQS60": (None, MAP_AND_SCORE),
          "7xlUkHCd-gU": (None, MAP_AND_SCORE), "y5mLcMDKhA": ("1728:972:0:54", []), "bls_gnuo6bQ": ("1712:964:8:58", []),
          "Nt-0qipdSfk": (None, []), "hjDXclS8FCo": (None, MAP_AND_SCORE), "XD7pOGqj5AI": (None, []),
          "oKb5BrB7vNg": (None, MAP_AND_SCORE), "lUI09mQGEdA": (None, MAP_AND_SCORE), "5lNqTW9qFqs": (None, MAP_AND_SCORE),
          "YI9KjALM9q8": (None, MAP_AND_SCORE), "JReOUveKesY": (None, []), "aICPp4iQeTY": (None, [])}
UNCUT_PANELS = [(8, 932, 212, 122), (1625, 35, 215, 100)]     # the logo and serve balls of the scoreboard, and the channel's
PIPELINE_FPS, MARGIN = 30, 10     # modal_app.PIPELINE_FPS / PIPELINE_FPS_MARGIN
PY = sys.executable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vid")
    ap.add_argument("--weights", default=str(ROOT / "Models" / "tennis_ball_v1.pt"))
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--motion", action="store_true")
    ap.add_argument("--height", type=int)
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--prepare", action="store_true", help="only rewrite the video, for running the models later")
    ap.add_argument("--marked-at", type=float, default=0.42, help="where in the video the court was marked (mark_court.py --pos)")
    a = ap.parse_args()
    if a.vid not in EXAM_LIGHT and a.vid not in SCOREBOARD:
        raise SystemExit(f"{a.vid} is not an exam match")
    src = Path(glob.glob(str(ROOT / "Training" / "*" / f"{a.vid}*.mp4"))[0])
    out = ROOT / "Training" / "exam_runs" / a.vid
    run = out / a.tag
    run.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(src))
    fps, w, h = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    video, suffix = src, ""
    full_w, full_h = w, h
    crop, panels = EDITED.get(a.vid, (None, []))
    scale = a.height and (a.height != h or a.vid in EDITED)
    if a.vid in UNCUT:
        thin, fps = frame_copies.even_thinning(frame_copies.frame_rate(frame_copies.picture_times(src)) or fps, PIPELINE_FPS, 0.0)
        suffix, video = "_1080p", out / "video_30fps_1080p.mp4"
        if not video.exists():
            main_view.rewrite(src, video, thin, fps, UNCUT_PANELS)
    elif fps > PIPELINE_FPS + MARGIN or scale:
        times = frame_copies.picture_times(src)
        thin, new_fps = frame_copies.even_thinning(frame_copies.frame_rate(times) or fps, PIPELINE_FPS, min(times, default=0.0))
        filters = [thin] + ([f"crop={crop}"] if crop else [])
        filters += [f"scale={'1920' if crop else '-2'}:{a.height}:flags=area"] if scale else []
        filters += [f"drawbox={x}:{y}:{bw}:{bh}:color=gray:t=fill" for x, y, bw, bh in panels]
        suffix = f"_{a.height}p" if scale else ""
        video = out / f"video_30fps{suffix}.mp4"
        if not video.exists():
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-map", "0:v:0",
                            "-map", "0:a?", "-vf", ",".join(filters), "-c:v", "libx264", "-preset", "superfast",
                            "-crf", "17", "-c:a", "copy", "-movflags", "+faststart", str(video)], check=True)
        fps = new_fps
        if scale:
            w, h = 1920 if crop else round(w * a.height / h / 2) * 2, a.height

    if a.prepare:
        return
    court = np.asarray(json.load(open(ROOT / "Training" / "auto_label_cache" / "courts.json"))[a.vid]["H"])
    if crop:                                               # courts.json was fitted with the borders still there
        cw, ch, cx, cy = map(int, crop.split(":"))
        court = np.array([[full_w / cw, 0, -cx * 1920 / cw], [0, full_h / ch, -cy * 1080 / ch], [0, 0, 1]]) @ court
    to_1080 = np.diag([1920 / w, 1080 / h, 1.0])           # courts.json fits live in 1920x1080 pixels
    matrix = out / f"image_to_court{suffix}.npy"
    np.save(matrix, np.linalg.inv(np.linalg.inv(to_1080) @ court))   # video pixels -> court cm, like calibration.py

    cands, players = run / "raw_ball.csv", out / f"raw_players{suffix}.csv"
    if not cands.exists():
        cmd = [PY, "-B", str(ROOT / "Code" / "extract_raw_ball_detections.py"), str(video), str(cands),
               "--imgsz", str(config.ball_inference_imgsz(w)), "--half", "--model", os.path.abspath(a.weights)]
        if not players.exists():
            cmd += ["--players-out", str(players)]
        if a.motion:
            cmd.append("--motion")
        if a.vid in UNCUT:
            np.save(run / "skip.npy", main_view.nobody_there(np.load(video.with_suffix(".on.npy")), fps))
            cmd += ["--skip", str(run / "skip.npy")]
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        subprocess.run(cmd, check=True, cwd=ROOT / "Code", env=env)
    import camera_steady
    marked_s = a.marked_at * camera_steady.probe(video)[1]
    extra = ["--marked-at", str(marked_s)]
    if a.camera:
        path = out / "camera_path.json"
        if not path.exists():
            camera_steady.save_path(path, *camera_steady.camera_path(video, marked_s, hwaccel=True))
        extra += ["--camera", str(path)]
    if (out / "looks.npz").exists():                       # from train_play_judge.py look
        extra += ["--looks", str(out / "looks.npz")]
    subprocess.run([PY, "-B", str(ROOT / "Code" / "offline_full_report.py"), "--cands", str(cands),
                    "--players", str(players), "--matrix", str(matrix), "--frame-height", str(h),
                    "--frame-width", str(w), "--match-type", "doubles" if a.vid in DOUBLES else "singles",
                    "--out-dir", str(run), "--video", str(video), "--fps", str(fps), *extra],
                   check=True, cwd=ROOT / "Code", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    print("done:", run)


if __name__ == "__main__":
    main()
