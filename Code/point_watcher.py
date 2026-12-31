"""Who won the point? Judged by two networks that watch the video around its end.

The rest of the engine follows the ball. These networks see what a person would see: the last shots, how the players stop,
turn away or play on, and they hear it. For every rally they get the five seconds up to 2.7 s after its last hit or bounce,
15 pictures a second: the whole court, the far half enlarged and, for the second network, a full-size window that follows the
ball. Made by Training/train_point_watcher.py on matches with a scoreboard, which was covered up. On their own they are right
less often than the engine, but they are wrong about other points, so call_certainty weighs both.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

import camera_steady
import detection
import point_finder
import video_cuts

WEIGHTS = Path(__file__).with_name("point_watcher.npz")
STEPS, EVERY = 80, 2                                 # pictures a network sees at once, and every how many frames
AFTER_S = 2.7                                        # how long after the rally's last event they end
JUDGED_S = 0.3, 2.6                                  # the winner is read off this long after it
STILL_S = 1.6                                        # ... and whether play goes on until here
W, H = 1920, 1080                                    # every video is looked at in this size
WHOLE, FAR, CLOSE = (512, 288), (512, 176), 224      # the three views
WHOLE_2, FAR_2 = (384, 216), (384, 132)              # the first two are smaller for the second network
GREY = 114
BALL_BOXES, BALL_WITHIN_S, BALL_CONFIDENCE = 6, 3.0, 0.25        # nobody plays where fewer balls are seen
MARKS = 5                                            # ball boxes per frame shown to the networks, the surest ones
RATE, COLUMNS, WINDOW, PITCHES = 16000, 60, 512, 40  # sound: samples and columns a second, samples per column
HEAR = np.arange(-4, 8)                              # columns heard with each picture
NEAR_HIT, FAR_HIT, PLAY, NEAR_WON = 0, 1, 5, 6       # of the seven answers per picture
TOLD = ["watched_1", "watched_2", "watched_play", "watched_return"]
AT_ONCE = 4                                          # rallies read at the same time


# ------------------------------------------------------------------ the networks
def _shift(x, steps, share=8):
    """Every picture also gets a few of the numbers of the one before and the one after it."""
    n, c, h, w = x.shape
    x, k = x.view(n // steps, steps, c, h, w), c // share
    out = x.clone()
    out[:, :-1, :k], out[:, -1, :k] = x[:, 1:, :k], 0
    out[:, 1:, k:2 * k], out[:, 0, k:2 * k] = x[:, :-1, k:2 * k], 0
    return out.view(n, c, h, w)


class Watcher(nn.Module):
    """views: 2 or 3. The picture layers are the first ten of YOLOv8n."""

    def __init__(self, views, wide=256):
        super().__init__()
        from ultralytics.nn.tasks import DetectionModel
        self.L = nn.ModuleList(DetectionModel("yolov8n.yaml", verbose=False).model[:10])
        marks = lambda: nn.Sequential(nn.Conv2d(5, 16, 5, 2, 2), nn.BatchNorm2d(16), nn.SiLU(), nn.Conv2d(16, 32, 3, 2, 1),
                                      nn.BatchNorm2d(32), nn.SiLU(), nn.Conv2d(32, 32, 1))
        self.extra = nn.ModuleList(marks() for _ in range(1 if views == 2 else views))
        self.p4 = nn.ModuleList(nn.Conv2d(128, 32, 1) for _ in range(views))
        self.sum = nn.ModuleList(nn.Sequential(nn.Dropout(0.2), nn.Linear(32 * 32 + 128 + 256, wide), nn.LayerNorm(wide), nn.SiLU())
                                 for _ in range(views))
        self.snd = nn.Sequential(nn.Linear(len(HEAR) * PITCHES, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.2))
        self.mix = nn.Sequential(nn.Linear(views * wide + 128 + (3 if views == 2 else 8), 320), nn.LayerNorm(320), nn.SiLU(), nn.Dropout(0.3))
        self.rnn = nn.GRU(320, 224, 2, batch_first=True, bidirectional=True, dropout=0.3)
        self.out = nn.Sequential(nn.LayerNorm(448), nn.Dropout(0.3), nn.Linear(448, 7))

    def _see(self, k, x, marks, steps):
        L = self.L
        x = L[3](L[2](L[1](L[0](x))) + self.extra[min(k, len(self.extra) - 1)](marks))
        x = L[6](_shift(L[5](L[4](_shift(x, steps))), steps))
        deep = L[9](L[8](_shift(L[7](x), steps)))
        return self.sum[k](torch.cat([F.adaptive_avg_pool2d(self.p4[k](x), (4, 8)).flatten(1), x.amax((2, 3)), deep.mean((2, 3))], 1))

    def forward(self, views, sound, facts):
        """views: [(pictures (n, steps, 3, h, w) from 0 to 1, marks (n, steps, 5, h, w))]; sound, facts: (n, steps, ...) -> (n, steps, 7)"""
        n, steps = sound.shape[:2]
        flat = lambda t: t.flatten(0, 1).to(memory_format=torch.channels_last)
        seen = [self._see(k, flat(x), flat(m), steps).view(n, steps, -1) for k, (x, m) in enumerate(views)]
        return self.out(self.rnn(self.mix(torch.cat([*seen, self.snd(sound), facts], 2)))[0])


def load(weights=WEIGHTS):
    """The two networks, ready to ask."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nets = []
    with np.load(weights) as f:
        for k, views in (("1/", 2), ("2/", 3)):
            net = Watcher(views)
            net.load_state_dict({n[2:]: torch.from_numpy(f[n]).float() if f[n].dtype == np.float16 else torch.from_numpy(f[n])
                                 for n in f.files if n.startswith(k)})
            nets.append(net.to(device).to(memory_format=torch.channels_last).eval())
    return nets


# ------------------------------------------------------------------ the sound
def hear(video):
    """(columns, pitches) how loud it is, against the usual for this video; None without sound"""
    cmd = ["ffmpeg", "-loglevel", "error", "-i", str(video), "-map", "0:a:0", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"]
    x = np.frombuffer(subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout, np.float32)
    n = int(len(x) / RATE * COLUMNS)
    if not n:
        return None
    mel, hz = (lambda f: 2595 * np.log10(1 + f / 700)), (lambda m: 700 * (10 ** (m / 2595) - 1))
    p, bins = hz(np.linspace(mel(60), mel(7800), PITCHES + 2)), np.fft.rfftfreq(WINDOW, 1 / RATE)
    pitch = np.array([np.clip(np.minimum((bins - a) / (b - a), (c - bins) / (c - b)), 0, None) for a, b, c in zip(p, p[1:], p[2:])],
                     np.float32).T
    shape, out = np.hanning(WINDOW).astype(np.float32), np.zeros((n, PITCHES), np.float32)
    x = np.pad(x, (WINDOW // 2, WINDOW))
    for a in range(0, n, 4096):
        at = (np.arange(a, min(n, a + 4096)) * RATE / COLUMNS).astype(int)
        out[a:a + 4096] = np.log(np.abs(np.fft.rfft(x[at[:, None] + np.arange(WINDOW)] * shape, axis=1)) @ pitch + 1e-3)
    return (out - out.mean(0)) / (out.std(0) + 0.3)


# ------------------------------------------------------------------ the pictures
def _far_view(px):
    """The matrix that cuts the far half of the court, with room for the players, out of the picture"""
    back, net = px([[2377, -137], [2377, 960]]), px([[1188, -137], [1188, 960]])
    cm = np.linalg.norm(back[1] - back[0]) / 1097
    x0, x1 = back[:, 0].min() - 300 * cm, back[:, 0].max() + 300 * cm
    y0, y1 = back[:, 1].min() - 330 * cm, net[:, 1].max() + 10
    w, h, ratio = x1 - x0, y1 - y0, FAR[0] / FAR[1]
    if w / h < ratio:
        x0, x1 = x0 - (h * ratio - w) / 2, x1 + (h * ratio - w) / 2
    else:
        y0 -= 0.6 * (w / ratio - h)
    s = FAR[0] / (x1 - x0)
    return np.array([[s, 0, -x0 * s], [0, s, -y0 * s]])


class Court:
    """Where the court is in a video, drawn the way the networks know it"""

    def __init__(self, matrix):
        """matrix: picture (W x H) -> court cm"""
        inverse = np.linalg.inv(matrix)

        def px(p):
            q = np.c_[np.asarray(p, float), np.ones(len(p))] @ inverse.T
            return q[:, :2] / q[:, 2:]
        self.views = np.array([[WHOLE[0] / W, 0, 0], [0, WHOLE[1] / H, 0]]), _far_view(px)
        self.maps = [self._draw(lambda c, M=M: px(c) @ M[:, :2].T + M[:, 2], size, True) for M, size in zip(self.views, (WHOLE, FAR))]
        self.full = self._draw(px, (W, H), False)

    def far(self, picture):
        M = self.views[1]
        sharp = picture if M[0, 0] > 0.6 else cv2.GaussianBlur(picture, (0, 0), 0.35 / M[0, 0])
        return cv2.warpAffine(sharp, M, FAR, flags=cv2.INTER_LINEAR, borderValue=(GREY,) * 3)

    @staticmethod
    def _draw(at, size, net):
        out, whole = np.zeros(size[::-1], np.uint8), lambda c: np.round(np.clip(at(c), -9999, 9999)).astype(np.int32)
        cv2.fillPoly(out, [whole([[0, -137], [2377, -137], [2377, 960], [0, 960]])], 110)
        cv2.fillPoly(out, [whole([[0, 0], [2377, 0], [2377, 823], [0, 823]])], 180)
        if net:
            a, b = whole([[1188.5, -137], [1188.5, 960]]).tolist()
            cv2.line(out, a, b, 255, 2)
        return out


def _cuts(small):
    """At which of these small grey pictures in a row the video was cut (video_cuts)"""
    change, n = np.abs(np.diff(small, axis=0)).mean((1, 2)), video_cuts.AROUND
    return [i + 1 for i in range(n - 1, len(change) - n + 1) if video_cuts.stands_out(change[i - n + 1:i + n], n - 1, 0)]


class Reader:
    """Reads the pictures of a rally's end from the video, with everything the networks want to know about them"""

    def __init__(self, video, balls, path, matrix, fps, doubles, camera=None, covered=()):
        """balls: every ball box, and matrix: picture -> court, both in the marked view and the video's own pixels; path: from
        point_finder.ball_path; camera: camera_steady path; covered: parts of the picture (shares: left, top, right, bottom) to
        grey out, such as a scoreboard"""
        self.video, self.fps, self.doubles, self.covered = video, fps, doubles, covered
        self.camera = camera if camera and any(p is not None for p in camera[1]) else None
        cap = cv2.VideoCapture(str(video))
        self.size, self.frames = (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        smaller = W / self.size[0], H / self.size[1]
        self.court, self.sound = Court(matrix @ np.diag([1 / smaller[0], 1 / smaller[1], 1])), hear(video)
        self.path = path * [W / point_finder.WIDTH, W / point_finder.WIDTH, 1]
        balls = balls.sort_values(["frame", "confidence"], ascending=[True, False])
        self.balls = (balls[["pixel_x", "pixel_y", "confidence"]].to_numpy(float) * [*smaller, 1]).astype(np.float32)
        self.first_ball = np.searchsorted(np.sort(balls.frame.to_numpy()), np.arange(self.frames + 2 * EVERY))
        self.sure_ball = np.sort(balls.frame[balls.confidence > BALL_CONFIDENCE].to_numpy())

    def _raw(self, first, count):
        """(picture W x H, matrix that moves it into the marked view or None) from this frame on"""
        cap = detection._open_at_frame(self.video, cv2.VideoCapture(str(self.video)), first)
        maps = camera_steady.maps(np.arange(first, first + count), *self.camera, self.fps, *self.size) if self.camera else None
        to, back = np.diag([W / self.size[0], H / self.size[1], 1.0]), np.diag([self.size[0] / W, self.size[1] / H, 1.0])
        for i in range(count):
            ok, picture = cap.read()
            if not ok:
                break
            if picture.shape[:2] != (H, W):
                picture = cv2.resize(picture, (W, H), interpolation=cv2.INTER_AREA)
            yield picture, None if maps is None else to @ maps[i] @ back
        cap.release()

    def _steady(self, picture, move, corner=(0, 0), size=(W, H)):
        """This part of the picture in the marked view, with what is covered in grey"""
        (x, y), (w, h) = corner, size
        if move is None:
            picture = picture[y:y + h, x:x + w].copy()
        else:
            picture = cv2.warpPerspective(picture, np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1.0]]) @ move, size, borderValue=(GREY,) * 3)
        for left, top, right, bottom in self.covered:
            picture[max(int(top * H) - y, 0):max(int(bottom * H) - y, 0), max(int(left * W) - x, 0):max(int(right * W) - x, 0)] = GREY
        return picture

    def pictures(self, first, count):
        """The whole pictures from this frame on, in the marked view, with the covered parts grey"""
        return (self._steady(picture, move) for picture, move in self._raw(first, count))

    def read(self, end):
        """end: the frame of the rally's last event -> what both networks need, or None when the video ends here"""
        first = max(0, int(round(end + AFTER_S * self.fps)) // 2 * 2 - EVERY * STEPS)
        frames = first + EVERY * np.arange(STEPS)
        there = (frames < self.frames) & self.busy(frames)
        whole = np.full((STEPS, *WHOLE[::-1], 3), GREY, np.uint8)
        far = np.full((STEPS, *FAR[::-1], 3), GREY, np.uint8)
        close = np.full((STEPS, 2, CLOSE, CLOSE, 3), GREY, np.uint8)
        corner, small = self.corners(frames), []
        for i, (picture, move) in enumerate(self._raw(first, EVERY * STEPS)):
            t = i // EVERY
            close[t, i % EVERY] = self._steady(picture, move, corner[t], (CLOSE, CLOSE))
            if i % EVERY == 0:
                seen = self._steady(picture, move)
                whole[t], far[t] = cv2.resize(seen, WHOLE, interpolation=cv2.INTER_AREA), self.court.far(seen)
            grey = cv2.cvtColor(picture[::4, ::4], cv2.COLOR_BGR2GRAY).astype(np.float32)
            small.append(cv2.resize(grey, video_cuts.SIZE, interpolation=cv2.INTER_AREA))
        if len(small) < EVERY * STEPS:
            there &= np.arange(STEPS) < len(small) // EVERY
        for cut in _cuts(np.array(small)) if len(small) > 2 * video_cuts.AROUND else []:
            there &= frames >= first + cut if first + cut <= end else frames < first + cut
        return self.describe(frames, there, whole, far, close) if there.any() else None

    def busy(self, frames):
        """Is a ball about?"""
        around = [np.searchsorted(self.sure_ball, frames + k * BALL_WITHIN_S * self.fps) for k in (1, -1)]
        return around[0] - around[1] >= BALL_BOXES

    def corners(self, frames):
        """The top left corner of the window that follows the ball"""
        at = self.path[np.minimum(frames, len(self.path) - 1), :2]
        return np.round(np.clip(at - CLOSE / 2, 0, [W - CLOSE, H - CLOSE])).astype(int)

    def describe(self, frames, there, whole, far, close):
        """The three views of these frames with everything else the networks get; there: which of them count"""
        corner = self.corners(frames)
        for pictures in (whole, far, close):
            pictures[~there] = GREY
        marks = np.full((STEPS, 2, MARKS, 3), -99, np.float32)
        for t in np.flatnonzero(there):
            for j in (0, 1):
                a, b = self.first_ball[frames[t] + j:frames[t] + j + 2]
                marks[t, j, :min(b - a, MARKS)] = self.balls[a:b][:MARKS]
        heard = np.zeros((STEPS, len(HEAR), PITCHES), np.float32)
        if self.sound is not None:
            at = np.round(frames / self.fps * COLUMNS).astype(int)[:, None] + HEAR
            known = (at >= 0) & (at < len(self.sound)) & there[:, None]
            heard = np.where(known[..., None], self.sound[np.clip(at, 0, len(self.sound) - 1)], 0)
        corner[~there] = 0
        speed = np.zeros((STEPS, 2))
        speed[1:] = np.clip((corner[1:] - corner[:-1]) / 100, -3, 3) * (there[1:] & there[:-1])[:, None]
        seen = np.where(there, self.path[np.minimum(frames, len(self.path) - 1), 2], 0)
        facts = np.stack([there, np.full(STEPS, self.doubles), np.full(STEPS, self.sound is not None), seen,
                          (corner[:, 0] - 848) / 600 * there, (corner[:, 1] - 428) / 300 * there, *speed.T], 1)
        inside = np.stack([self.court.full[y:y + CLOSE, x:x + CLOSE] if ok else np.zeros((CLOSE, CLOSE), np.uint8) for (x, y), ok in zip(corner, there)])
        return dict(whole=whole, far=far, close=close, inside=inside, corner=corner.astype(np.float32), marks=marks,
                    sound=heard.reshape(STEPS, -1).astype(np.float32), facts=facts.astype(np.float32), frames=frames, there=there)


# ------------------------------------------------------------------ asking the networks
def _dots(marks, scale, shift, size):
    """(steps, 2, h, w): a soft dot, as bright as it is sure, for every ball box of this frame and the next"""
    w, h = size
    reach = torch.arange(-4, 5, device=marks.device)
    dot = torch.exp(-reach.float() ** 2 / (2 * 1.6 ** 2))
    dot = dot[:, None] * dot
    x, y = (torch.round(marks[..., k] * scale[k] + shift[k]).long() for k in (0, 1))
    ok = (marks[..., 2] > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    gx, gy = x[..., None, None] + reach[None, :], y[..., None, None] + reach[:, None]
    ok = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h) & ok[..., None, None]
    bright = torch.where(ok, marks[..., 2, None, None] * dot, 0.0)
    at = gy.clamp(0, h - 1) * w + gx.clamp(0, w - 1)
    return torch.zeros(len(marks), 2, h * w, device=marks.device).scatter_reduce_(2, at.flatten(2), bright.flatten(2), "amax").view(-1, 2, h, w)


def views(b, court):
    """The pictures and their marks for each of the two networks: what Reader.describe gives, on the graphics card"""
    there, big = b["facts"][:, 0], []
    rgb = lambda x: x.permute(0, 3, 1, 2).flip(1).float() / 255
    for name, drawn, M in zip(("whole", "far"), court.maps, court.views):
        x = rgb(b[name])
        grey = x.mean(1, keepdim=True)
        before = torch.zeros_like(grey)
        before[1:] = (grey[1:] - grey[:-1]) * 4 * (there[1:] * there[:-1])[:, None, None, None]
        after = torch.zeros_like(before)
        after[:-1] = before[1:]
        size = x.shape[:1:-1]
        lines = torch.from_numpy(drawn).to(x.device).float()[None, None].expand(len(x), 1, -1, -1) / 255
        dots = _dots(b["marks"], (M[0, 0], M[1, 1]), (M[0, 2], M[1, 2]), size)
        big.append((x, torch.cat([dots, lines, before.clamp(-1, 1), after.clamp(-1, 1)], 1)))
    smaller = [tuple(F.interpolate(t, size=size[::-1], mode="bilinear", align_corners=False) for t in v) for v, size in zip(big, (WHOLE_2, FAR_2))]
    now, following = rgb(b["close"][:, 0]), rgb(b["close"][:, 1])
    marks = b["marks"].clone()
    marks[..., :2] -= b["corner"][:, None, None]
    shown = lambda t: t[:, None, None, None].expand(-1, 1, CLOSE, CLOSE)
    close = now, torch.cat([_dots(marks, (1, 1), (0, 0), (CLOSE, CLOSE)), b["inside"][:, None].float() / 255,
                            ((following - now).mean(1, keepdim=True) * 4).clamp(-1, 1), shown(b["facts"][:, 3])], 1)
    return big, [*smaller, close]


@torch.inference_mode()
def ask(nets, court, rally):
    """(2, steps, 7): what each network answers for every picture (log odds)"""
    device = next(nets[0].parameters()).device
    b = {k: torch.from_numpy(v).to(device) for k, v in rally.items() if k not in ("frames", "there")}
    out = []
    with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
        for net, seen, facts in zip(nets, views(b, court), (b["facts"][:, :3], b["facts"])):
            out.append(net([(x[None], m[None]) for x, m in seen], b["sound"][None], facts[None])[0].float().cpu().numpy())
    return np.stack(out)


def read_off(answers, rally, end, near_hit_last, fps):
    """TOLD for one rally, in log odds: the near side won, by each network; play goes on after the end; the other side hits the
    ball back after it"""
    after = (rally["frames"] - end) / fps
    judged = rally["there"] & (after > JUDGED_S[0]) & (after <= JUDGED_S[1])
    still = rally["there"] & (after > JUDGED_S[0]) & (after <= STILL_S)
    if not judged.any() or not still.any():
        return [np.nan] * len(TOLD)
    both = answers.mean(0)
    return [*answers[:, judged, NEAR_WON].mean(1), both[still, PLAY].mean(), both[still, FAR_HIT if near_hit_last else NEAR_HIT].max()]


def watch(events, reader, nets=None):
    """One row per rally: its rally_id and TOLD, nan where nothing could be seen"""
    nets = nets or load()
    rallies = []
    for r, e in events.groupby("rally_id"):
        hits = e[e.event_type == "hit"].sort_values("frame")
        rallies.append((r, int(e.frame.max()), len(hits) > 0 and hits.player_side.iloc[-1] == "near"))
    told = []
    with ThreadPoolExecutor(AT_ONCE) as ahead:
        waiting = []
        for i, (r, end, near) in enumerate(rallies):
            while len(waiting) < 2 * AT_ONCE and i + len(waiting) < len(rallies):
                waiting.append(ahead.submit(reader.read, rallies[i + len(waiting)][1]))
            rally = waiting.pop(0).result()
            told.append([r, *([np.nan] * len(TOLD) if rally is None else read_off(ask(nets, reader.court, rally), rally, end, near, reader.fps))])
    return pd.DataFrame(told, columns=["rally_id", *TOLD])
