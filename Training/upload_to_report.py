"""How many uploads end in a report: short pieces of real matches, saved the way different phones save them, go through the
real web app on this computer (upload in pieces, court marking, detection, points, report). Nothing is sent to the cloud.

    python Training/upload_to_report.py OUT_DIR [name ...]      -> OUT_DIR/results.csv, one row per upload
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "Code")]
RUNS = ROOT / "Training" / "exam_runs"
PIECE = 8 * 1024 * 1024
WORKERS = 5
HEVC = ["-c:v", "hevc_nvenc", "-b:v", "12M", "-tag:v", "hvc1"]
H264 = ["-c:v", "h264_nvenc", "-b:v", "14M", "-pix_fmt", "yuv420p"]
AAC = ["-c:a", "aac", "-b:a", "128k"]
UNEVEN = "setpts='PTS+(0.004*sin(N*1.7)+0.002*sin(N*0.31))/TB'"          # phones do not take their pictures at even times
HDR = ["-c:v", "hevc_nvenc", "-profile:v", "main10", "-pix_fmt", "p010le", "-b:v", "16M", "-tag:v", "hvc1",
       "-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc"]

# name: (match, start second, seconds, video filter, encoder and file options, file type)
KINDS = {
    "iphone_hevc": ("lGhyuHr3yek", 60, 150, None, [*HEVC, *AAC], "mov"),
    "iphone_4k": ("mAZ0_2fYReU_s1", 30, 120, "scale=3840:2160", ["-c:v", "hevc_nvenc", "-b:v", "30M", "-tag:v", "hvc1", *AAC], "mov"),
    "iphone_4k60": ("mAZ0_2fYReU_s3", 20, 100, "scale=3840:2160,fps=60", ["-c:v", "hevc_nvenc", "-b:v", "50M", "-tag:v", "hvc1", *AAC], "mov"),
    "iphone_hdr": ("YI9KjALM9q8", 100, 150, "format=p010le", [*HDR, *AAC], "mov"),
    "iphone_upside_down": ("5lNqTW9qFqs", 60, 150, "hflip,vflip", [*HEVC, *AAC], "turned"),
    "iphone_trimmed": ("JReOUveKesY", 200, 150, None, [*HEVC, *AAC], "trimmed"),
    "iphone_two_sounds": ("mqlqrA7Vk7Q", 100, 150, None, [*HEVC, *AAC, "-map", "0:v:0", "-map", "0:a:0", "-map", "0:a:0"], "mov"),
    "android_uneven": ("YCRwTk-vIWs", 60, 150, UNEVEN, [*H264, *AAC, "-fps_mode", "passthrough", "-enc_time_base", "1/90000"], "mp4"),
    "android_60": ("lUI09mQGEdA", 30, 150, "fps=60", [*H264, *AAC], "mp4"),
    "android_dark_24": ("VmAJb-1wqdE", 100, 150, "fps=24", [*H264, *AAC], "mp4"),
    "no_sound": ("bls_gnuo6bQ", 60, 150, None, [*H264, "-an"], "mp4"),
    "small_720p": ("7xlUkHCd-gU", 60, 150, "scale=1280:720", [*H264, *AAC], "mp4"),
    "fps_25": ("XD7pOGqj5AI", 300, 150, None, [*H264, *AAC], "mp4"),
    "fps_50": ("Nt-0qipdSfk", 60, 150, "fps=50", [*H264, *AAC], "mp4"),
    "doubles": ("TCiGekz3NIA", 600, 180, None, [*H264, *AAC], "mp4"),
    "doubles_hevc": ("vYhlvjCenpM", 900, 180, None, [*HEVC, *AAC], "mov"),
    "very_short": ("FHKh3CLIxMA", 100, 25, None, [*H264, *AAC], "mp4"),
    "nobody_plays": ("XQ0P5aH3Kes", 1, 60, "loop=1500:1:0", [*H264, *AAC], "mp4"),
    "phone_up_late": ("YI9KjALM9q8", 100, 150, None, [*H264, *AAC], "late"),
    "empty_court": ("AausIZwctbQ", 0, 15, "loop=2:360:0", [*H264, "-an"], "mp4"),
    "fast_start_missing": ("5fTw6ytQS60", 60, 150, None, [*H264, *AAC, "-movflags", "-faststart"], "mp4"),
    "matroska": ("JjTnY3O61Jw", 30, 150, None, [*H264, *AAC], "mkv"),
    "web_recorder_android": ("Zi5lvqmDCoM_s1", 30, 150, None, ["-c:v", "libvpx", "-b:v", "8M", "-deadline", "realtime", "-cpu-used", "8", "-c:a", "libopus"], "webm"),
    "web_recorder_iphone": ("hjDXclS8FCo", 200, 150, None, [*H264, *AAC, "-movflags", "frag_keyframe+empty_moov+default_base_moof"], "recorded.mp4"),
}
RECORDED = {"web_recorder_android", "web_recorder_iphone"}
EMPTY = ROOT / "Training" / "empty_courts"        # nobody plays there and nobody marked them: any court marking will do


def source(match):
    empty = EMPTY / f"{match}.mp4"
    return empty if empty.exists() else RUNS / match / "video_30fps_1080p.mp4"


def make_file(name, folder):
    match, start, seconds, video_filter, options, kind = KINDS[name]
    ending = {"turned": "mov", "trimmed": "mov", "recorded.mp4": "mp4", "late": "mp4"}.get(kind, kind)
    out = folder / f"{name}.{ending}"
    if out.exists():
        return out
    ff = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    first = folder / f"{name}.first.{ending}" if kind in ("turned", "trimmed", "late") else out
    subprocess.run([*ff, "-ss", str(start), "-t", str(seconds), "-i", str(source(match)),
                    *(["-vf", video_filter] if video_filter else []), *options, str(first)], check=True)
    if kind == "turned":         # held the other way round: the file only says "turn me by 180 degrees"
        subprocess.run([*ff, "-display_rotation", "180", "-i", str(first), "-c", "copy", str(out)], check=True)
    elif kind == "trimmed":      # trimmed on the phone: the cut lies between two whole pictures, the file says where to start
        subprocess.run([*ff, "-ss", "7.3", "-i", str(first), "-c", "copy", str(out)], check=True)
    elif kind == "late":         # record was pressed first: 40 s of a phone being carried around, then it hangs on the fence
        carried = "[0:v]trim=0:40,setpts=PTS-STARTPTS,crop=480:270:'700+400*sin(t)':'700+90*sin(2*t)',scale=1920:1080,rotate='0.6*sin(t)'"
        subprocess.run([*ff, "-i", str(first), "-filter_complex", f"{carried},setsar=1[a];[0:v]setsar=1[b];[0:a]atrim=0:40,asetpts=PTS-STARTPTS[c];"
                        "[a][c][b][0:a]concat=n=2:v=1:a=1[v][s]", "-map", "[v]", "-map", "[s]", *options, str(out)], check=True)
    if first != out:
        first.unlink()
    return out


def known_points(match, height):
    """The seven court points, as a player would mark them."""
    import cv2
    import numpy as np
    import court_detect
    marked = "lGhyuHr3yek" if (EMPTY / f"{match}.mp4").exists() else match
    court = np.linalg.inv(np.load(RUNS / marked / "image_to_court_1080p.npy"))
    at = cv2.perspectiveTransform(np.array([[p] for p in court_detect.POINTS.values()], float), court)[:, 0] * height / 1080
    return {label: [float(x), float(y)] for label, (x, y) in zip(court_detect.POINTS, at)}


class Here:
    """Stands in for a cloud function: runs the same code in this process."""
    def __init__(self, function):
        self.run, self.result, self.jobs = function.get_raw_f(), None, []

    def remote(self, *args):
        return self.run(*args)

    def spawn(self, *args):
        call = Call(self.run, args)
        self.jobs.append(call)
        return call

    def starmap(self, rows):
        return [self.run(*row) for row in rows]


class Call(threading.Thread):
    def __init__(self, run, args):
        super().__init__(daemon=True)
        self.run_it, self.args, self.error = run, args, None
        self.start()

    def run(self):
        try:
            self.value = self.run_it(*self.args)
        except Exception as e:
            self.error = e

    def get(self):
        self.join()
        if self.error:
            raise self.error
        return self.value


def local_app(folder):
    os.environ.pop("ANTHROPIC_API_KEY", None)             # no written tips: those cost money, and the report comes without them too
    import dev_server
    import point_finder
    m = dev_server.modal_app
    m.MODELS_DIR = str(folder / "models")
    Path(m.MODELS_DIR).mkdir(exist_ok=True)
    for name, source in ((m.BALL_MODEL_NAME, ROOT / "runs/detect/tennis_ball_m3/weights/best.pt"), (m.PLAYER_MODEL_NAME, ROOT / "Code/yolo26s.pt"),
                         (m.LOOKS_NAME, ROOT / "Models/dinov2_vits14.pt")):              # no speech model: the score is not listened for
        if not (target := Path(m.MODELS_DIR) / name).exists():
            shutil.copy(source, target)
    for name in ("detect_chunk_remote", "camera_path_remote", "hear_score_remote", "merge_detection_remote", "run_cpu_pipeline_remote", "make_watch_copy_remote",
                 "to_pipeline_fps_remote", "run_full_job_remote", "finish_upload_remote", "finish_recording_remote"):
        setattr(m, name, Here(getattr(m, name)))
    m._alert_players = lambda *a: None
    whole = point_finder.run
    point_finder.run = lambda *a, **k: whole(*a, **{**k, "workers": WORKERS})        # 32 on the server
    accounts = dev_server.accounts.Accounts(dev_server._store)
    dev_server.accounts.PW_ROUNDS = 1000
    _, team = accounts.create_team("Test", "coachk", "password1", "Coach")
    from fastapi.testclient import TestClient
    client = TestClient(m.web_app.get_raw_f()())

    def sign_in(name):                        # a player each: one player may only start a few matches a day
        accounts.join_team(team["code"], name, "password1", name)
        client.headers["x-session"] = accounts.new_session(name)
    return m, client, sign_in


def one(m, client, name, video):
    """Upload it, mark the court, wait. -> what the player would see"""
    import calibration
    match, data, row = KINDS[name][0], video.read_bytes(), dict(name=name, match=KINDS[name][0], mb=round(video.stat().st_size / 1e6))
    pieces = [data[i:i + PIECE] for i in range(0, len(data), PIECE)]

    def ask(method, path, **k):
        r = client.request(method, path, **k)
        if r.status_code != 200:
            raise RuntimeError(f"{path.split('/')[2]} answered {r.status_code}: {r.text[:200]}")
        return r.json()

    recorded = name in RECORDED
    job = ask("POST", "/api/record/init", data={"mime": "video/webm"})["job_id"] if recorded else \
        ask("POST", "/api/upload/init", data={"size": len(data), "chunk_size": PIECE})["job_id"]
    for i, piece in enumerate(pieces):
        ask("PUT", f"/api/upload/{job}/part/{i}", content=piece)
    if recorded:
        ask("POST", f"/api/record/{job}/finish", data={"pieces": len(pieces), "size": len(data), "segments": "[0]"})
    else:
        ask("POST", f"/api/upload/{job}/complete", data={"upload_seconds": 60})
    status = lambda: ask("GET", f"/api/status/{job}")
    while status()["stage"] == "preparing":
        time.sleep(1)
    assert status()["stage"] == "uploaded", status()
    for at in (0, 60) if name == "phone_up_late" else (0,):       # as the page does
        if client.request("GET", f"/api/frame/{job}", params={"at": at}).status_code != 200:
            break
        guess = ask("GET", f"/api/court-guess/{job}")
        if guess.get("ok"):
            break
    row["court"] = f"found at {at} s" if guess.get("ok") else "marked"
    path = m._job_paths(job)
    points = guess["points"] if guess.get("ok") else known_points(match, calibration.extract_calibration_frame(path["video_path"]).shape[0])
    began = time.time()
    ask("POST", "/api/calibrate", data=dict(job_id=job, points_json=json.dumps(points), player1_name="A", player2_name="B",
                                            match_type="doubles" if name.startswith("doubles") else "singles"))
    while (now := status())["stage"] not in ("done", "error"):
        time.sleep(2)
    row.update(stage=now["stage"], minutes=round((time.time() - began) / 60, 1), message=now.get("message"),
               reason=json.loads(Path(path["job_dir"], "status.json").read_text(encoding="utf-8")).get("detail", ""))
    if now["stage"] == "done":
        profile = ask("GET", f"/api/profile/{job}")
        row.update(points=profile.get("match", {}).get("points_scored"), report=bool(profile.get("players")),
                   old_step="formation" not in Path(path["events_csv_path"]).read_text(encoding="utf-8").split("\n", 1)[0])
        for _ in range(60):
            if os.path.exists(path["watch_path"]):
                break
            time.sleep(2)
        row["video"] = os.path.exists(path["watch_path"])
    return row


def main():
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    m, client, sign_in = local_app(folder)
    done, results = [], folder / "results.csv"
    for name in sys.argv[2:] or KINDS:
        try:
            sign_in(name.replace("_", "")[:20])
            row = one(m, client, name, make_file(name, folder))
        except Exception as e:
            traceback.print_exc()
            row = dict(name=name, match=KINDS[name][0], stage="error", reason=repr(e)[:300])
        done.append(row)
        print("RESULT", row, flush=True)
        columns = ["name", "match", "mb", "court", "stage", "minutes", "points", "report", "video", "old_step", "message", "reason"]
        with open(results, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, columns)
            w.writeheader()
            w.writerows(done)
    good = sum(bool(r.get("report")) for r in done)
    print(f"{good} of {len(done)} uploads ended in a report")


if __name__ == "__main__":
    main()
