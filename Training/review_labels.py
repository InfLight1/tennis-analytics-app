"""One-key review of hard auto-labels (far side, frames the model misses).

Run:  .venv\\Scripts\\python.exe Training\\review_labels.py      then open http://localhost:8790
      add --exam for the exam answer key (Training/exam_labels, port 8791): no suggested circle, click the ball
      or press N
      add --noball for the no-ball check (Training/noball_review, port 8792): the ring is the model's guess;
      Y = it is a moving ball, click = a moving ball elsewhere, N = no moving ball anywhere (balls lying still don't count)
      add --wrongbox for the wrong-box check (Training/wrongbox_review, port 8793): the ring is where the app put the
      ball on a frame with no ball in play; Y = the ring is on a real ball (any ball), click = the ring is off but
      that is the ball it meant, N = the ring is on something that is not a ball
      add --extra for the every-ball check (Training/extra_review, port 8794): training pictures labeled with one ball,
      the yellow ring = a box the model drew that the labels don't have (green rings = balls already labeled);
      Y = the ring is on a moving ball (in play or not), click = a moving ball the ring just misses, N = not a moving ball
Keys: Enter = next frame, answer unchanged; Y = the circle is on a moving ball over our court (keep)
      N = not a ball / wrong thing (drop)
      click the ball = move the label there and keep it
      Backspace = go back one; S = skip a frame with an edit on it (person, comments): left out of scoring
Kept frames are written to Training/auto_labels/<vid>/reviewed/ (images + YOLO labels). Decisions are saved
after every key in Training/auto_labels/<vid>/review/decisions.json, so you can stop and come back any time.
"""
import glob, json, os, shutil, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

EXAM = "--exam" in sys.argv
NOBALL = "--noball" in sys.argv
WRONGBOX = "--wrongbox" in sys.argv
EXTRA = "--extra" in sys.argv
ROOT = ("Training/exam_labels" if EXAM else "Training/noball_review" if NOBALL else "Training/wrongbox_review" if WRONGBOX
        else "Training/extra_review" if EXTRA else "Training/auto_labels")
PORT = 8791 if EXAM else 8792 if NOBALL else 8793 if WRONGBOX else 8794 if EXTRA else 8790
W, H = 1920, 1080
LOCK = threading.Lock()   # key presses can arrive together: one save at a time


def items():
    out = []
    for rj in sorted(glob.glob(f"{ROOT}/*/review/review.json")):
        vid = os.path.basename(os.path.dirname(os.path.dirname(rj)))
        dec = load_dec(vid)
        for it in json.load(open(rj)):
            out.append({"vid": vid, **it, "decision": dec.get(it["name"])})
    return out


def load_dec(vid):
    p = f"{ROOT}/{vid}/review/decisions.json"
    return json.load(open(p)) if os.path.exists(p) else {}


def save(vid, name, ok, box, skip=False):
    dec = load_dec(vid)
    dec[name] = {"ok": ok, "box": box, "skip": True} if skip else {"ok": ok, "box": box}
    json.dump(dec, open(f"{ROOT}/{vid}/review/decisions.json", "w"), indent=0)
    if EXTRA:
        return   # extra balls are added to the training labels by build_dataset_m1.py, nothing to copy
    out = f"{ROOT}/{vid}/reviewed"
    img, lbl = f"{out}/images/{name}.jpg", f"{out}/labels/{name}.txt"
    if ok:
        os.makedirs(f"{out}/images", exist_ok=True); os.makedirs(f"{out}/labels", exist_ok=True)
        shutil.copy(f"{ROOT}/{vid}/review/images/{name}.jpg", img)
        cx, cy, w, h = box
        w, h = max(w, 8.0), max(h, 8.0)
        open(lbl, "w").write(f"0 {cx / W:.6f} {cy / H:.6f} {w / W:.6f} {h / H:.6f}\n")
    else:
        for p in (img, lbl):
            if os.path.exists(p):
                os.remove(p)


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Ball label review</title>
<style>
body{margin:0;background:#111;color:#eee;font:15px system-ui,sans-serif}
#bar{display:flex;gap:18px;align-items:center;padding:8px 14px;background:#000}
#bar b{color:#ffd400}
#wrap{display:flex;gap:10px;padding:10px}
#main{position:relative;flex:1}
#main img{width:100%;display:block;cursor:crosshair}
#ring{position:absolute;border:2px solid #ffd400;border-radius:50%;pointer-events:none}
.have{position:absolute;border:2px solid #3ddc84;border-radius:50%;pointer-events:none}
#zoom,#zoom2{width:420px;height:420px;image-rendering:pixelated;border:1px solid #555;background:#000}
.k{display:inline-block;border:1px solid #777;border-radius:4px;padding:0 6px;margin:0 2px}
#done{padding:40px;font-size:20px}
</style></head><body>
<div id="bar"><span id="count"></span><span id="info"></span>
<span><span class="k">Y</span> ball &nbsp; <span class="k">Enter</span> next (no change) &nbsp; <span class="k">N</span> not a ball &nbsp; <span class="k">S</span> skip (edited frame) &nbsp; click = move &nbsp; <span class="k">Backspace</span> back</span></div>
<div id="wrap"><div id="main"><img id="img"><div id="ring"></div></div>
<div><canvas id="zoom" width="420" height="420"></canvas><div id="zinfo" style="padding:6px 0;color:#aaa">zoom 3x around the circle</div>
<canvas id="zoom2" width="420" height="420"></canvas><div style="padding:6px 0;color:#aaa">zoom 3x around the mouse</div></div></div>
<script>
let list=[], i=0;
const img=document.getElementById('img'), ring=document.getElementById('ring'), z=document.getElementById('zoom').getContext('2d');
async function load(){ list=await (await fetch('/items')).json();
  list.forEach(x=>{ if(x.decision && x.side==='?') x.box=x.decision.ok ? x.decision.box : null; });   // exam: show saved clicks
  i=list.findIndex(x=>!x.decision); if(i<0)i=list.length; show(); }
function show(){
  const left=list.filter(x=>!x.decision).length;
  document.getElementById('count').innerHTML=`<b>${list.length-left}</b> of ${list.length} done`;
  if(i>=list.length){ document.getElementById('wrap').innerHTML='<div id="done">All done. You can close this tab.</div>'; return; }
  const it=list[i];
  const said=!it.decision ? '' : it.decision.skip ? ' · your answer: skipped' : it.decision.ok ? ' · your answer: ball (ring)' : ' · your answer: no ball';
  document.getElementById('info').textContent= it.side==='xb' ? `${it.vid} · Y if the yellow ring is on a moving ball (in play or not), click a moving ball it just misses, N if not a moving ball (still balls don't count; green = already labeled)${said}` :
    it.side==='wb' ? `${it.vid} (${it.set}) · Y if the ring is on a real ball (any ball, moving or still), N if it is on something else; click if the ring just misses a ball${said}` :
    it.side==='nb' ? `${it.vid} · Y if the ring is on a moving ball, click a moving ball elsewhere, N if no moving ball anywhere (still balls don't count)${said}` :
    it.side==='?' ? `${it.vid} · exam: click the ball in play, N if none (zoom follows the mouse)${said}` :
    `${it.vid} · ${it.side} side · ${it.model_found?'model saw it':'model missed it'}${it.fill?' · filled from path':''}`;
  img.src=`/img/${it.vid}/${it.image||it.name}.jpg`;
  img.decode().then(place).catch(()=>{ img.onload=place; });
}
function place(){
  const it=list[i], s=img.clientWidth/1920;
  document.querySelectorAll('.have').forEach(e=>e.remove());
  (it.labeled||[]).forEach(b=>{ const d=document.createElement('div'), r=Math.max(Math.max(b[2],b[3])/2+10,16/s);
    d.className='have'; d.style.left=(b[0]*s-r*s)+'px'; d.style.top=(b[1]*s-r*s)+'px'; d.style.width=d.style.height=(2*r*s)+'px';
    document.getElementById('main').appendChild(d); });
  if(!it.box){ ring.style.display='none'; z.drawImage(img,0,0,1920,1080,0,105,420,236); return; }
  ring.style.display='block';
  const r=Math.max(Math.max(it.box[2],it.box[3])/2+10, 16/s);
  ring.style.left=(it.box[0]*s-r*s)+'px'; ring.style.top=(it.box[1]*s-r*s)+'px';
  ring.style.width=ring.style.height=(2*r*s)+'px';
  z.imageSmoothingEnabled=false; z.fillRect(0,0,420,420);
  z.drawImage(img,it.box[0]-70,it.box[1]-70,140,140,0,0,420,420);
  z.strokeStyle='#ffd400'; z.lineWidth=2; z.beginPath(); z.arc(210,210,Math.max(it.box[2],it.box[3])*1.5+18,0,7); z.stroke();
}
function next(){   // next frame, answer untouched; past the end, back to the first frame still unanswered
  i++; if(i>=list.length){ const j=list.findIndex(x=>!x.decision); if(j>=0) i=j; } show();
}
function decide(ok,box,skip){
  const it=list[i]; box=box||it.box;
  if(ok && !box) return;   // exam: no suggestion, click the ball
  if(!ok && it.side==='?') box=null;   // exam: no ball / skipped keeps no ring
  it.decision={ok,box,skip}; it.box=box; i++; show();
  fetch('/decide',{method:'POST',body:JSON.stringify({vid:it.vid,name:it.name,ok,box,skip:!!skip})})
    .catch(()=>alert('Could not save: is review_labels.py still running?'));
}
img.addEventListener('click',e=>{ const s=1920/img.clientWidth, it=list[i];
  decide(true,[e.offsetX*s,e.offsetY*s,(it.box&&it.box[2])||12,(it.box&&it.box[3])||12]); });
document.addEventListener('keydown',e=>{
  if(i>=list.length && e.key!=='Backspace')return;
  if(e.key==='Enter'){e.preventDefault(); next();}   // move on, change nothing
  else if(e.key==='y'||e.key==='Y'){decide(true);}
  else if(e.key==='n'||e.key==='N'){decide(false);}
  else if(e.key==='s'||e.key==='S'){decide(false,null,true);}
  else if(e.key==='Backspace'){e.preventDefault(); if(i>0){i--; show();}}
});
img.addEventListener('mousemove',e=>{ const it=list[i]; if(!it||it.box)return; const s=1920/img.clientWidth;
  const x=e.offsetX*s, y=e.offsetY*s; z.imageSmoothingEnabled=false; z.fillRect(0,0,420,420);
  z.drawImage(img,x-70,y-70,140,140,0,0,420,420); z.strokeStyle='#ffd400'; z.strokeRect(195,195,30,30); });
const z2=document.getElementById('zoom2').getContext('2d');
img.addEventListener('mousemove',e=>{ const s=1920/img.clientWidth, x=e.offsetX*s, y=e.offsetY*s;
  z2.imageSmoothingEnabled=false; z2.fillStyle='#000'; z2.fillRect(0,0,420,420);
  z2.drawImage(img,x-70,y-70,140,140,0,0,420,420); z2.strokeStyle='#ffd400'; z2.strokeRect(195,195,30,30); });
window.addEventListener('resize',()=>{ if(i<list.length) place(); });
load();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        try:
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.end_headers()
            for k in range(0, len(body), 65536):   # one big write stalled on Windows past ~190 KB (Dec 16)
                self.wfile.write(body[k:k + 65536])
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass   # the browser moved on to the next frame before this one finished loading

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        if path == "/items":
            return self._send(200, json.dumps(items()).encode(), "application/json")
        if path.startswith("/img/"):
            vid, name = path[5:].split("/", 1)
            p = os.path.normpath(f"{ROOT}/{vid}/review/images/{os.path.basename(name)}")
            if p.startswith(os.path.normpath(ROOT)) and os.path.exists(p):
                return self._send(200, open(p, "rb").read(), "image/jpeg")
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if urlparse(self.path).path != "/decide":
            return self._send(404, b"", "text/plain")
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not os.path.isdir(f"{ROOT}/{os.path.basename(d['vid'])}/review"):
            return self._send(400, b"", "text/plain")
        with LOCK:
            save(os.path.basename(d["vid"]), os.path.basename(d["name"]), bool(d["ok"]), [float(v) for v in d["box"]] if d.get("box") else None, bool(d.get("skip")))
        self._send(200, b"ok", "text/plain")


if __name__ == "__main__":
    print(f"Review page: http://localhost:{PORT}  (Ctrl+C to stop)")
    try:
        class Server(ThreadingHTTPServer):
            allow_reuse_address = False   # Windows would let a second copy share the port and serve old pages
        Server(("127.0.0.1", PORT), Handler).serve_forever()
    except KeyboardInterrupt:
        print("Stopped. Your answers are saved.")
