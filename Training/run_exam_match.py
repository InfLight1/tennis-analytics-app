"""Run one exam match through the app's whole chain on this laptop, the way an upload goes through it.

Steps (all into Training/exam_runs/<vid>/<tag>/): 60/50 fps videos are rewritten at 30 fps with the app's own
ffmpeg settings, the court comes from the hand-checked fit in courts.json (an app user taps or confirms the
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
from video_splits import POINT_EXAM, SCOREBOARD  # noqa: E402

DOUBLES = {"mzwn-XM7fS8", "6yZtZLDnrpA"}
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
    ap.add_argument("--marked-at", type=float, default=0.42, help="where in the video the court was marked (mark_court.py --pos)")
    a = ap.parse_args()
    if a.vid not in POINT_EXAM and a.vid not in SCOREBOARD:
        raise SystemExit(f"{a.vid} is not an exam match")
    src = Path(glob.glob(str(ROOT / "Training" / "*" / f"{a.vid}*.mp4"))[0])
    out = ROOT / "Training" / "exam_runs" / a.vid
    run = out / a.tag
    run.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(src))
    fps, w, h = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    video, suffix = src, ""
    scale = a.height and a.height != h
    if fps > PIPELINE_FPS + MARGIN or scale:
        filters = [f"fps={min(PIPELINE_FPS, round(fps))}"] + ([f"scale=-2:{a.height}:flags=area"] if scale else [])
        suffix = f"_{a.height}p" if scale else ""
        video = out / f"video_30fps{suffix}.mp4"
        if not video.exists():
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-map", "0:v:0",
                            "-map", "0:a?", "-vf", ",".join(filters), "-c:v", "libx264", "-preset", "superfast",
                            "-crf", "17", "-c:a", "copy", "-movflags", "+faststart", str(video)], check=True)
        fps = min(fps, PIPELINE_FPS)
        if scale:
            w, h = round(w * a.height / h / 2) * 2, a.height

    court = np.asarray(json.load(open(ROOT / "Training" / "auto_label_cache" / "courts.json"))[a.vid]["H"])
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
    subprocess.run([PY, "-B", str(ROOT / "Code" / "offline_full_report.py"), "--cands", str(cands),
                    "--players", str(players), "--matrix", str(matrix), "--frame-height", str(h),
                    "--frame-width", str(w), "--match-type", "doubles" if a.vid in DOUBLES else "singles",
                    "--out-dir", str(run), "--video", str(video), "--fps", str(fps), *extra],
                   check=True, cwd=ROOT / "Code", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    print("done:", run)


if __name__ == "__main__":
    main()
