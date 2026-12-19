"""Point answer key for exam matches: watch the video, press a few keys per serve attempt.

Writes Training/exam_points/<video id>.csv in ground_truth_points.csv format with explicit serves
(serve_number, ending_shot, near_player, check=ok), ready for Code/score_test_set.py and Code/score_advice.py.
Frames are counted at 30 fps (the app turns 60 fps uploads into 30 fps before the point rules run);
start_s / end_s keep the video time as well. Saves after every key, so it resumes where you left off.

Usage: .venv\\Scripts\\python.exe Training\\point_labeler.py <video id> [port]   -> http://localhost:8796
Only for exam matches: never train on, tune on or auto-label a video once it has an answer key.
"""
import csv, glob, json, os, re, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "Training" / "exam_points"
FPS = 30
COLS = ["point_id", "start_frame", "end_frame", "server", "winner", "ending", "serve_number",
        "ending_shot", "near_player", "check", "tracked", "start_s", "end_s"]


def find_video(vid):
    hits = [p for d in ("exam_videos", "online_videos", "exam_new")
            for p in glob.glob(str(ROOT / "Training" / d / f"{glob.escape(vid)}*.mp4"))]
    if len(hits) != 1:
        raise SystemExit(f"Expected one video for {vid}, found {hits}")
    return Path(hits[0])


def to_rows(state):
    """Finished attempts -> truth rows. Winner follows from the ending and who hit the last ball."""
    rows = []
    for i, a in enumerate(state["attempts"], 1):
        server, end = a["server"], a["ending"]
        other = {"near": "far", "far": "near"}
        if end == "fault":
            ending = "double_fault" if a["serve_number"] == 2 else "first_fault"
            winner = other[server] if ending == "double_fault" else ""
            shot = "serve"
        elif end == "ace":
            ending, winner, shot = "winner", server, "serve"
        elif end in ("net", "long", "wide"):
            ending, winner, shot = end, other[a["hitter"]], a["shot"]
        elif end == "winner":
            ending, winner, shot = "winner", a["hitter"], a["shot"]
        else:
            ending, winner, shot = "other", "", ""
        rows.append({"point_id": i, "start_frame": round(a["start"] * FPS), "end_frame": round(a["end"] * FPS),
                     "server": server, "winner": winner, "ending": ending, "serve_number": a["serve_number"],
                     "ending_shot": shot, "near_player": a["near_player"], "check": "ok", "tracked": "",
                     "start_s": f"{a['start']:.2f}", "end_s": f"{a['end']:.2f}"})
    return rows


def save(vid, state):
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / f"{vid}.json").write_text(json.dumps(state, indent=1), encoding="utf-8")
    with open(OUT_DIR / f"{vid}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(to_rows(state))


PAGE = r"""<!doctype html><meta charset="utf-8"><title>Point answer key</title>
<style>
body{margin:0;background:#111;color:#eee;font:15px system-ui;display:grid;grid-template-columns:1fr 340px;height:100vh}
video{width:100%;max-height:100vh;background:#000}
aside{padding:12px;overflow:auto;border-left:1px solid #333}
.prompt{background:#2a3b1f;padding:10px;border-radius:6px;font-size:17px;margin-bottom:10px;min-height:44px}
kbd{background:#333;border-radius:3px;padding:0 5px}
table{width:100%;border-collapse:collapse;font-size:13px}td{padding:2px 4px;border-bottom:1px solid #222}
tr.cur{background:#332}.keys{font-size:12px;color:#aaa;line-height:1.6}
</style>
<div><video id="v" src="/video" controls preload="auto"></video></div>
<aside>
<div class="prompt" id="p"></div>
<div id="st"></div>
<div class="keys">
<b>Serve:</b> <kbd>1</kbd> near player serves, <kbd>2</kbd> far player serves (press at the toss/contact)<br>
<b>End:</b> <kbd>F</kbd> fault (1st or double, automatic) <kbd>A</kbd> ace / serve not returned<br>
<kbd>N</kbd> into the net <kbd>L</kbd> long <kbd>S</kbd> wide <kbd>W</kbd> winner <kbd>?</kbd> can't tell<br>
then who hit that last ball <kbd>1</kbd> near <kbd>2</kbd> far, then the shot
<kbd>R</kbd> return <kbd>G</kbd> groundstroke <kbd>V</kbd> volley/overhead<br>
<b>Fix:</b> <kbd>X</kbd> cancel open attempt <kbd>Z</kbd> undo last <kbd>T</kbd> flip 1st/2nd serve of last
<kbd>E</kbd> players changed ends<br>
<b>Video:</b> <kbd>Space</kbd> play <kbd>&larr;</kbd><kbd>&rarr;</kbd> 3 s <kbd>,</kbd><kbd>.</kbd> one frame
<kbd>[</kbd><kbd>]</kbd> speed <kbd>B</kbd> mark end of reviewed part
</div>
<table id="t"></table>
</aside>
<script>
const v = document.getElementById("v");
let S = __STATE__, open = null, step = null;
const other = {near:"far", far:"near"};
function save(){ fetch("/save", {method:"POST", body: JSON.stringify(S)}); }
function lastNum(server, t){
  const a = S.attempts[S.attempts.length-1];
  return a && a.server === server && a.ending === "fault" && a.serve_number === 1 && t - a.end < 40 ? 2 : 1;
}
function render(){
  const p = document.getElementById("p");
  p.textContent = !open ? "Waiting for a serve: 1 near serves, 2 far serves" :
    step === "hitter" ? "Who hit the last ball? 1 near, 2 far" :
    step === "shot" ? "Which shot was it? R return, G groundstroke, V volley/overhead" :
    `Serve ${open.serve_number} by ${open.server} player: how did it end?`;
  const pts = S.attempts.filter(a => !(a.ending === "fault" && a.serve_number === 1)).length;
  document.getElementById("st").innerHTML = `${S.attempts.length} serve attempts, ${pts} points. Near end: ${S.near}.
    Speed ${v.playbackRate}x. Reviewed to ${S.review_end != null ? S.review_end.toFixed(1)+" s" : "(not set)"}`;
  document.getElementById("t").innerHTML = S.attempts.slice(-14).reverse().map(a =>
    `<tr><td>${a.start.toFixed(1)}s</td><td>${a.server} s${a.serve_number}</td><td>${a.ending}</td>
     <td>${a.hitter||""}</td><td>${a.shot||""}</td></tr>`).join("");
}
function finish(){ S.attempts.push(open); open = null; step = null; save(); render(); }
document.addEventListener("keydown", e => {
  const k = e.key.toLowerCase(), t = v.currentTime;
  if (e.key === " ") { e.preventDefault(); v.paused ? v.play() : v.pause(); return; }
  if (e.key === "ArrowLeft") { v.currentTime = t - 3; return; }
  if (e.key === "ArrowRight") { v.currentTime = t + 3; return; }
  if (k === ",") { v.pause(); v.currentTime = t - 1/30; return; }
  if (k === ".") { v.pause(); v.currentTime = t + 1/30; return; }
  if (k === "[") { v.playbackRate = Math.max(0.25, v.playbackRate - 0.25); render(); return; }
  if (k === "]") { v.playbackRate = Math.min(3, v.playbackRate + 0.25); render(); return; }
  if (k === "b") { S.review_end = t; save(); render(); return; }
  if (k === "e") { S.near = S.near === "player_1" ? "player_2" : "player_1"; save(); render(); return; }
  if (k === "z") { if (open) open = null; else S.attempts.pop(); step = null; save(); render(); return; }
  if (k === "x") { open = null; step = null; render(); return; }
  if (k === "t") { const a = S.attempts[S.attempts.length-1]; if (a) { a.serve_number = 3 - a.serve_number; save(); render(); } return; }
  if (!open && (k === "1" || k === "2")) {
    const server = k === "1" ? "near" : "far";
    open = {start: t, end: t, server, serve_number: lastNum(server, t), near_player: S.near};
    if (S.review_start == null) S.review_start = Math.max(0, t - 2);
    render(); return;
  }
  if (!open) return;
  if (step === "hitter" && (k === "1" || k === "2")) { open.hitter = k === "1" ? "near" : "far"; step = "shot"; render(); return; }
  if (step === "shot" && "rgv".includes(k)) { open.shot = {r:"return", g:"groundstroke", v:"volley"}[k]; finish(); return; }
  if (step) return;
  const ends = {f:"fault", a:"ace", n:"net", l:"long", s:"wide", w:"winner", "?":"other"};
  if (ends[k] || e.key === "?") {
    open.ending = ends[k] || "other"; open.end = t;
    if (["net","long","wide","winner"].includes(open.ending)) { step = "hitter"; render(); }
    else finish();
  }
});
v.addEventListener("ratechange", render);
render();
</script>"""


def main():
    vid = sys.argv[1]
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8796
    video = find_video(vid)
    state_file = OUT_DIR / f"{vid}.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else \
        {"video": vid, "near": "player_1", "attempts": [], "review_start": None, "review_end": None}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/":
                body = PAGE.replace("__STATE__", json.dumps(state)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/video":
                size = video.stat().st_size
                m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
                start = int(m.group(1)) if m and m.group(1) else 0
                end = int(m.group(2)) if m and m.group(2) else size - 1
                end = min(end, start + 8 * 2**20 - 1, size - 1)   # browsers seek with ranges; send 8 MB at a time
                self.send_response(206 if m else 200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(end - start + 1))
                self.end_headers()
                with open(video, "rb") as f:
                    f.seek(start)
                    try:
                        self.wfile.write(f.read(end - start + 1))
                    except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                        pass
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/save":
                return self.send_error(404)
            new = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.clear()
            state.update(new)
            save(vid, state)
            self.send_response(204)
            self.end_headers()

    print(f"{vid}: {len(state['attempts'])} attempts saved so far -> http://localhost:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    main()
