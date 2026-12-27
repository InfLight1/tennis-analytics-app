"""
test_recording_assembly.py

Smoke test for "Record match": the page uploads a recording in small byte
pieces (cut wherever the browser's recorder hands them over), sometimes in
several parts (after "Continue recording"), and modal_app.assemble_recording
must turn them back into one video OpenCV can read with the right frame count.

Makes fragmented-MP4 and WebM test recordings with ffmpeg (the formats iPhone
Safari and Android Chrome record), cuts them into uneven pieces, and checks:
1. One part, fragmented MP4 -> readable video, all frames kept.
2. Two parts (MP4) -> both joined end to end.
3. One part, WebM -> readable video.
4. A broken second part is skipped; the good part still comes through.
5. A match over the length limit keeps its first part.
6. An iPhone's own file (HDR picture, a second sound track only Apple can read) can be rewritten and gives a copy phones play.

Needs ffmpeg on the PATH (skips otherwise). Run directly:
    python Code/test_recording_assembly.py
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import modal_app  # noqa: E402
import phone_colour  # noqa: E402

FPS, SECONDS = 30, 4


def make_recording(path, fmt):
    args = ["-f", "lavfi", "-i", f"testsrc=size=640x360:rate={FPS}", "-t", str(SECONDS)]
    if fmt == "mp4":
        out = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "frag_keyframe+empty_moov+default_base_moof", "-f", "mp4"]
    else:
        out = ["-c:v", "libvpx-vp9", "-deadline", "realtime", "-f", "webm"]
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args, *out, path], check=True)


def cut_into_pieces(path, parts_dir, start_index, sizes=(70_000, 33_000, 120_000)):
    data = open(path, "rb").read()
    i, pos = start_index, 0
    while pos < len(data):
        n = sizes[(i - start_index) % len(sizes)]
        with open(os.path.join(parts_dir, f"{i:06d}.part"), "wb") as f:
            f.write(data[pos:pos + n])
        pos += n
        i += 1
    return i


def frames_of(path):
    cap = cv2.VideoCapture(path)
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    return n


def run_case(name, recordings, broken_last=False):
    work = tempfile.mkdtemp()
    try:
        parts = os.path.join(work, "parts")
        os.makedirs(parts)
        starts, i = [], 0
        for k, fmt in enumerate(recordings):
            src = os.path.join(work, f"src{k}.{fmt}")
            make_recording(src, fmt)
            if broken_last and k == len(recordings) - 1:
                with open(src, "wb") as f:
                    f.write(os.urandom(50_000))       # garbage part
            starts.append(i)
            i = cut_into_pieces(src, parts, i)
        out = os.path.join(work, "video.mp4")
        frames, fps, used = modal_app.assemble_recording(parts, work, out, i, starts)
        good = len(recordings) - (1 if broken_last else 0)
        ok = frames == good * FPS * SECONDS and used == good and abs(frames_of(out) - frames) < 1
        ok = ok and modal_app.recording_coverage(i, starts, used) == {
            "parts_used": good, "parts_expected": len(recordings), "partial": broken_last}
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {frames:.0f} frames at {fps:.0f} fps from {used} part(s)")
        return ok
    finally:
        shutil.rmtree(work, ignore_errors=True)


def long_match():
    """A match over the limit keeps its first part instead of being refused, and says how long it was."""
    work, limit = tempfile.mkdtemp(), modal_app.MAX_VIDEO_MINUTES
    try:
        path = os.path.join(work, "video.mp4")
        make_recording(path, "mp4")
        modal_app.MAX_VIDEO_MINUTES = 1 / 60
        untouched = modal_app._within_limit(path, 1, work) == 1 and not os.path.exists(os.path.join(work, modal_app.CUT_NAME))
        kept = modal_app._within_limit(path, 75, work)
        ok = untouched and 0.9 < kept * 60 < SECONDS - 0.5 and abs(frames_of(path) / FPS - kept * 60) < 0.1
        with open(os.path.join(work, modal_app.CUT_NAME)) as f:
            ok = ok and json.load(f) == {"minutes": 75} and sorted(os.listdir(work)) == [modal_app.CUT_NAME, "video.mp4"]
        print(f"{'PASS' if ok else 'FAIL'}  a match over the limit keeps its first part ({kept * 60:.1f} s of {SECONDS})")
        return ok
    finally:
        modal_app.MAX_VIDEO_MINUTES = limit
        shutil.rmtree(work, ignore_errors=True)


def iphone_file():
    work = tempfile.mkdtemp()
    try:
        src, even, watch = (os.path.join(work, n) for n in ("in.mov", "even.mp4", "watch.mp4"))
        # adpcm_ima_qt stands in for Apple's sound: like it, an mp4 can't hold it
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                        "testsrc=size=1280x720:rate=60,setparams=color_trc=arib-std-b67",
                        "-f", "lavfi", "-i", "sine", "-map", "0", "-map", "1", "-map", "1", "-t", "2", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p10le", "-c:a:0", "aac", "-c:a:1", "adpcm_ima_qt", src], check=True)
        made = [subprocess.run(args, capture_output=True).returncode == 0
                for args in (modal_app.to_pipeline_fps_args(src, even, "fps=30"), modal_app.watch_copy_args(src, watch))]

        def streams(path):
            return subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,pix_fmt", "-of", "csv=p=0", path],
                                  capture_output=True, text=True).stdout.split()
        ok = all(made) and frames_of(even) == 60 and streams(even) == ["h264,yuv420p", "aac"] and streams(watch) == ["h264,yuv420p", "aac"]
        ok = ok and phone_colour.is_hdr(even) and not phone_colour.is_hdr(watch)
        print(f"{'PASS' if ok else 'FAIL'}  an iPhone's HDR file with a second sound track")
        return ok
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    if not shutil.which("ffmpeg"):
        print("SKIP: ffmpeg not found")
        sys.exit(0)
    results = [
        run_case("one part, fragmented MP4", ["mp4"]),
        run_case("two parts, MP4", ["mp4", "mp4"]),
        run_case("one part, WebM", ["webm"]),
        run_case("broken second part skipped", ["mp4", "mp4"], broken_last=True),
        long_match(),
        iphone_file(),
    ]
    sys.exit(0 if all(results) else 1)
