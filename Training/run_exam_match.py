"""Run one exam match through the app's whole chain on this laptop, the way an upload goes through it.

Steps (all into Training/exam_runs/<vid>/<tag>/): 60/50 fps videos are rewritten at 30 fps with the app's own
ffmpeg settings, the court comes from the hand-checked fit in courts.json (an app user taps or confirms the
court the same way), the ball and player models run on every frame (extract_raw_ball_detections.py), then
offline_full_report.py runs linker -> points -> report. Score with Code/score_test_set.py once the answer key
from point_labeler.py is done.

Usage: python Training/run_exam_match.py <vid> [--weights best.pt] [--tag v1] [--motion]
"""
import argparse, glob, json, os, subprocess, sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Code"))
sys.path.insert(0, str(ROOT / "Training"))
import config  # noqa: E402
from video_splits import POINT_EXAM  # noqa: E402

DOUBLES = {"mzwn-XM7fS8"}
PIPELINE_FPS, MARGIN = 30, 10     # modal_app.PIPELINE_FPS / PIPELINE_FPS_MARGIN
PY = sys.executable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vid")
    ap.add_argument("--weights", default=str(ROOT / "Models" / "tennis_ball_v1.pt"))
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--motion", action="store_true")
    a = ap.parse_args()
    if a.vid not in POINT_EXAM:
        raise SystemExit(f"{a.vid} is not an exam match")
    src = Path(glob.glob(str(ROOT / "Training" / "*" / f"{a.vid}*.mp4"))[0])
    out = ROOT / "Training" / "exam_runs" / a.vid
    run = out / a.tag
    run.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(src))
    fps, w, h = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    video = src
    if fps > PIPELINE_FPS + MARGIN:
        video = out / "video_30fps.mp4"
        if not video.exists():
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-map", "0:v:0",
                            "-map", "0:a?", "-vf", f"fps={PIPELINE_FPS}", "-c:v", "libx264", "-preset", "superfast",
                            "-crf", "17", "-c:a", "copy", "-movflags", "+faststart", str(video)], check=True)
        fps = PIPELINE_FPS

    court = np.asarray(json.load(open(ROOT / "Training" / "auto_label_cache" / "courts.json"))[a.vid]["H"])
    to_1080 = np.diag([1920 / w, 1080 / h, 1.0])           # courts.json fits live in 1920x1080 pixels
    matrix = out / "image_to_court.npy"
    np.save(matrix, np.linalg.inv(np.linalg.inv(to_1080) @ court))   # video pixels -> court cm, like calibration.py

    cands, players = run / "raw_ball.csv", out / "raw_players.csv"
    if not cands.exists():
        cmd = [PY, "-B", str(ROOT / "Code" / "extract_raw_ball_detections.py"), str(video), str(cands),
               "--imgsz", str(config.ball_inference_imgsz(w)), "--half", "--model", a.weights]
        if not players.exists():
            cmd += ["--players-out", str(players)]
        if a.motion:
            cmd.append("--motion")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        subprocess.run(cmd, check=True, cwd=ROOT / "Code", env=env)
    subprocess.run([PY, "-B", str(ROOT / "Code" / "offline_full_report.py"), "--cands", str(cands),
                    "--players", str(players), "--matrix", str(matrix), "--frame-height", str(h),
                    "--frame-width", str(w), "--match-type", "doubles" if a.vid in DOUBLES else "singles",
                    "--out-dir", str(run), "--video", str(video), "--fps", str(fps)],
                   check=True, cwd=ROOT / "Code", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    print("done:", run)


if __name__ == "__main__":
    main()
