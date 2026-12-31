"""Teach the two networks of Code/point_watcher.py from tuning matches with a scoreboard: who won the point?

    python Training/train_point_watcher.py pictures [vid ...]       what they look at -> exam_runs/<vid>/watch.* (1 GB a match)
    python Training/train_point_watcher.py learn <1|2> <0|1|2|all>  one network, on every match that is not in this group
                                                                    -> Models/point_watcher_<network>_<group>.pt (an hour or more)
    python Training/train_point_watcher.py watch <0|1|2>            what networks that never saw this group's matches say about
                                                                    them -> exam_runs/<vid>/watched.csv (for fit_call_certainty.py)
    python Training/train_point_watcher.py write                    the two that learned from all -> Code/point_watcher.npz

Nobody labels anything. point_watcher_rallies.csv holds the app's own hits and bounces, the cuts of the videos, and who won
each rally by the scoreboard, which is covered up in every picture. Where the app's call agrees with the scoreboard its last
events are taken as true as well; where it does not, only the ones before them. Learning to follow the ball and to tell play
from no play helps the networks to understand how a point ended.
"""
from collections import defaultdict
from pathlib import Path
import math
import random
import sys
import threading
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "Code"), str(ROOT / "Training")]
import point_watcher as pw  # noqa: E402
from mask_overlays import MASKS, SV  # noqa: E402
from run_exam_match import DOUBLES  # noqa: E402
from train_play_judge import BOARDS  # noqa: E402

RUNS, MODELS, RALLIES = ROOT / "Training/exam_runs", ROOT / "Models", Path(__file__).with_name("point_watcher_rallies.csv")
GROUPS = [["lGhyuHr3yek", "XD7pOGqj5AI", "JReOUveKesY", "swv1gRRUvMQ", "TCiGekz3NIA", "hjDXclS8FCo"],
          ["mAZ0_2fYReU_s1", "mAZ0_2fYReU_s2", "mAZ0_2fYReU_s3", "VmAJb-1wqdE", "5lNqTW9qFqs", "vYhlvjCenpM", "ZXs7vniJpKI", "lTyVR5LnRr8"],
          ["mqlqrA7Vk7Q", "YI9KjALM9q8", "6yZtZLDnrpA", "lUI09mQGEdA", "XQ0P5aH3Kes", "585n41Iksh0", "oKb5BrB7vNg", "y5mLcMDKhA", "JjTnY3O61Jw"]]
SHAKY_BOARD = {"hjDXclS8FCo", "oKb5BrB7vNg", "lTyVR5LnRr8", "y5mLcMDKhA", "JjTnY3O61Jw"}       # read less surely: they count less
UNTIL = {"6yZtZLDnrpA": 91}              # the rest of this match (after this point) is kept for tests
KINDS = ["hit near", "hit far", "bounce near", "bounce far", "net"]
EPOCHS, AT_ONCE, STEP_AFTER, READERS = 3, {1: 2, 2: 1}, {1: 3, 2: 4}, 7
RATE_PICTURES, RATE_REST = 1.5e-4, 6e-4


def reader(vid):
    f = RUNS / vid
    return pw.Reader(f / "video_30fps_1080p.mp4", pd.read_csv(f / "m3_1080/raw_ball.csv"), np.load(f / "m3_1080/ball_path.npy"),
                     np.load(f / "image_to_court_1080p.npy"), cv2.VideoCapture(str(f / "video_30fps_1080p.mp4")).get(cv2.CAP_PROP_FPS),
                     vid in DOUBLES, covered=BOARDS.get(vid) or MASKS.get(vid) or SV)


# ------------------------------------------------------------------ the pictures
def pictures(vid):
    """Every second picture where a ball is about, in the three views, as jpegs"""
    r = reader(vid)
    frames = np.arange(0, r.frames, pw.EVERY)
    frames = frames[r.busy(frames)]
    if vid in UNTIL:
        import score_vs_scoreboard
        truth = score_vs_scoreboard.load_truth(vid)
        frames = frames[frames < truth.time_s[truth.point == UNTIL[vid]].iloc[0] * r.fps]
    corners, at, starts, half = r.corners(frames), {f: i for i, f in enumerate(frames.tolist())}, [0], None
    with open(RUNS / vid / "watch.bin", "wb") as out:
        def save(picture):
            jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]
            out.write(jpeg.tobytes())
            starts.append(starts[-1] + len(jpeg))
        for f, picture in enumerate(r.pictures(0, int(frames[-1]) + 2)):
            i = at.get(f - f % pw.EVERY)
            if i is None:
                continue
            x, y = corners[i]
            window = picture[y:y + pw.CLOSE, x:x + pw.CLOSE]
            if f % pw.EVERY == 0:
                save(cv2.resize(picture, pw.WHOLE, interpolation=cv2.INTER_AREA))
                save(r.court.far(picture))
                half = window
            else:
                save(np.hstack([half, window]))
    np.savez(RUNS / vid / "watch.npz", frames=frames[:(len(starts) - 1) // 3], starts=np.array(starts))
    return len(frames)


# ------------------------------------------------------------------ what is known without anybody labelling
class Match:
    def __init__(self, vid, known):
        """known: this match's rows of point_watcher_rallies.csv"""
        self.vid, self.reader, self.files = vid, reader(vid), threading.local()
        with np.load(RUNS / vid / "watch.npz") as f:
            self.frames, self.starts = f["frames"], f["starts"]
        self.at = {f: i for i, f in enumerate(self.frames.tolist())}
        self.cuts = np.sort(known.frame[known.kind == "cut"].to_numpy())
        played = known[known.kind != "cut"].sort_values(["rally", "frame"], kind="stable")
        self.rallies = sorted(({"start": g.frame.min(), "end": g.frame.max(), "won": g.winner.iloc[0], "right": g.agreed.iloc[0] == 1,
                                "events": list(zip(g.frame, g.kind))} for _, g in played.groupby("rally")), key=lambda r: r["start"])
        q, fps, n = self.frames, self.reader.fps, len(self.frames)
        self.events, self.events_count = np.zeros((n, len(KINDS)), np.float32), np.zeros(n, np.float32)
        self.play, self.won, self.won_counts = np.full(n, np.nan, np.float32), np.full(n, np.nan, np.float32), np.zeros(n, np.float32)
        for i, r in enumerate(self.rallies):
            start, end, events, told = r["start"], r["end"], r["events"], isinstance(r["won"], str)
            following = self.rallies[i + 1]["start"] if i + 1 < len(self.rallies) else end + 20 * fps
            sure, good = told and r["right"], not told or r["right"]
            trusted = end if good or len(events) < 3 else events[-3][0]
            until = trusted + (2.5 if sure else 0.1) * fps
            self.events_count[(q >= start - 0.7 * fps) & (q <= until) & (q < following - 0.7 * fps)] = 1 if sure else 0.5
            self.play[(q >= start) & (q <= trusted)] = 1
            if sure:
                self.play[(q > end + 0.5 * fps) & (q < min(following - 3 * fps, end + 10 * fps))] = 0
            for frame, kind in events:
                if kind in KINDS:
                    k = KINDS.index(kind)
                    self.events[:, k] = np.maximum(self.events[:, k], np.clip(1.4 * (1 - np.abs(q - frame) / 2), 0, 1))
            if told:
                after = (q > end + 0.15 * fps) & (q <= end + 2.6 * fps) & (q < following - 0.5 * fps)
                later = self.cuts[self.cuts > end]
                if len(later):
                    after &= q < later[0]
                self.won[after] = r["won"] == "near"
                self.won_counts[after] = 20 / max(after.sum(), 1) * (0.4 if vid in SHAKY_BOARD else 1)

    def _jpegs(self, first, last):
        if not hasattr(self.files, "f"):
            self.files.f = open(RUNS / self.vid / "watch.bin", "rb")
        a, b = self.starts[3 * first], self.starts[3 * last + 3]
        self.files.f.seek(a)
        raw = np.frombuffer(self.files.f.read(b - a), np.uint8)
        return lambda k: cv2.imdecode(raw[self.starts[k] - a:self.starts[k + 1] - a], cv2.IMREAD_COLOR)

    def window(self, first, about, luck):
        """What the networks see from this frame on, and the answers. about: the frame between whose cuts it stays"""
        frames = max(0, first) // 2 * 2 + pw.EVERY * np.arange(pw.STEPS)
        i = np.array([self.at.get(f, -1) for f in frames.tolist()])
        there = i >= 0
        before, after = self.cuts[self.cuts <= about], self.cuts[self.cuts > about]
        if len(before):
            there &= frames >= before[-1]
        if len(after):
            there &= frames < after[0]
        if luck.random() < 0.25:                         # videos may end early
            there &= frames <= about + luck.integers(0, int(2.5 * self.reader.fps))
        whole, far = (np.full((pw.STEPS, *size[::-1], 3), pw.GREY, np.uint8) for size in (pw.WHOLE, pw.FAR))
        close = np.full((pw.STEPS, 2, pw.CLOSE, pw.CLOSE, 3), pw.GREY, np.uint8)
        seen = np.flatnonzero(there)
        if len(seen):
            jpeg = self._jpegs(i[seen[0]], i[seen[-1]])
            for t in seen:
                whole[t], far[t], both = (jpeg(3 * i[t] + k) for k in range(3))
                close[t] = both[:, :pw.CLOSE], both[:, pw.CLOSE:]
        out = self.reader.describe(frames, there, whole, far, close)
        take = lambda known, empty: np.where(there.reshape(-1, *[1] * (known.ndim - 1)), known[np.maximum(i, 0)], empty).astype(np.float32)
        return {**{k: v for k, v in out.items() if k not in ("frames", "there")}, "events": take(self.events, 0),
                "events_count": take(self.events_count, 0), "play": take(self.play, np.nan), "won": take(self.won, np.nan),
                "won_counts": take(self.won_counts, 0)}


class Windows(torch.utils.data.Dataset):
    """The windows of every epoch in a row: the end of each rally, some before it, some without play"""

    def __init__(self, vids):
        self.vids, self.matches, known = vids, None, pd.read_csv(RALLIES)
        self.known = {v: known[known.match == v] for v in vids}
        epochs = [self._choose(e) for e in range(EPOCHS)]
        self.per_epoch = min(map(len, epochs))
        self.items = [(e, k, w) for e, windows in enumerate(epochs) for k, w in enumerate(windows[:self.per_epoch])]

    def _choose(self, epoch):
        chosen, long = [], pw.STEPS * pw.EVERY
        for m, vid in enumerate(self.vids):
            luck, known = random.Random(epoch * 1000 + m), self.known[vid]
            fps = cv2.VideoCapture(str(RUNS / vid / "video_30fps_1080p.mp4")).get(cv2.CAP_PROP_FPS)
            for _, g in known[known.kind != "cut"].groupby("rally"):
                start, end, told = g.frame.min(), g.frame.max(), isinstance(g.winner.iloc[0], str)
                if told:
                    chosen.append((m, int(end + luck.uniform(0.8, 2.8) * fps) - long, end))
                a = start - int(luck.uniform(0.3, 2) * fps)
                while a + long * 0.8 < end:
                    chosen.append((m, a, a + long // 2))
                    a += int(long * luck.uniform(0.6, 1))
                if not told or luck.random() < 0.35:
                    chosen.append((m, int(luck.uniform(min(a, end), end + 4 * fps)) - long // 2, end))
        random.Random(epoch).shuffle(chosen)
        return chosen

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        if self.matches is None:
            cv2.setNumThreads(1)
            self.matches = [Match(v, self.known[v]) for v in self.vids]
        epoch, k, (m, first, about) = self.items[i]
        return {"match": m, **self.matches[m].window(first, about, np.random.default_rng(epoch * 99991 + k))}


# ------------------------------------------------------------------ learning
def _varied(seen, facts, sound):
    """Other light and colours, a little to the side, and half of them mirrored"""
    luck = lambda reach, k=1: reach * (torch.rand(1, k, 1, 1, device=facts.device) - 0.5)
    mirrored, out = random.random() < 0.5, []
    for x, marks in seen:
        x = ((x - 0.5) * (1 + luck(0.5)) * (1 + luck(0.2, 3)) + 0.5 + luck(0.3)).clamp(0, 1)
        moved = random.randint(-12, 12), random.randint(-24, 24) if x.shape[-1] > pw.CLOSE else random.randint(-16, 16)
        x, marks = (t.roll(moved, (-2, -1)) for t in (x, marks))
        out.append((x.flip(-1), marks.flip(-1)) if mirrored else (x, marks))
    facts = facts.clone()
    if mirrored:
        facts[:, [4, 6]] *= -1
    sound = sound * (random.random() > 0.2) + 0.2 * torch.randn_like(sound) * (sound != 0)
    return out, facts, sound


def _losses(told, b):
    mean = lambda loss, counts, least: (loss * counts).sum() / counts.sum().clamp(min=least)
    wrong = lambda k, truth: F.binary_cross_entropy_with_logits(told[..., k], truth.nan_to_num(), reduction="none")
    events = F.binary_cross_entropy_with_logits(told[..., :5], b["events"], reduction="none", pos_weight=told.new_tensor(4.0)).sum(-1)
    won = (wrong(pw.NEAR_WON, b["won"] * 0.9 + 0.05) * b["won_counts"] * b["won"].isfinite()).sum() / 20 / len(told)
    return mean(events, b["events_count"], 20) + 0.5 * mean(wrong(pw.PLAY, b["play"]), b["play"].isfinite().float(), 20) + won, won


def learn(which, group):
    from ultralytics import YOLO
    vids = [v for g, group_vids in enumerate(GROUPS) for v in group_vids if str(g) != group]
    torch.manual_seed(0)
    net = pw.Watcher(1 + which)
    pretrained = YOLO(str(ROOT / "Code/yolov8n.pt")).model.model[:10]
    net.L.load_state_dict(pretrained.state_dict())
    net = net.cuda().to(memory_format=torch.channels_last).train()
    for layer in net.L[:3]:
        layer.requires_grad_(False)
    still = [m for m in net.L.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for m in still:
        m.eval()
    looking = [p for p in net.L.parameters() if p.requires_grad]
    rest = [p for name, p in net.named_parameters() if not name.startswith("L.")]
    learner = torch.optim.AdamW([dict(params=looking), dict(params=rest)], lr=RATE_REST, weight_decay=0.03)
    scaler, windows, size, every = torch.amp.GradScaler("cuda"), Windows(vids), AT_ONCE[which], STEP_AFTER[which]
    courts = [reader(v).court for v in vids]
    loader = torch.utils.data.DataLoader(windows, size, num_workers=READERS, pin_memory=True, drop_last=True, prefetch_factor=4)
    steps, step, began, running = len(loader) // every, 0, time.time(), defaultdict(float)
    average = {k: v.detach().clone() for k, v in net.state_dict().items()}
    print(f"network {which}, without group {group}: {len(vids)} matches, {len(windows)} windows", flush=True)
    for n, b in enumerate(loader, 1):
        b = {k: v.cuda(non_blocking=True) if k != "match" else v for k, v in b.items()}
        seen, facts, sound = zip(*(_varied(pw.views({k: v[i] for k, v in b.items()}, courts[b["match"][i]])[which - 1],
                                           b["facts"][i], b["sound"][i]) for i in range(size)))
        views = [tuple(torch.stack(t) for t in zip(*view)) for view in zip(*seen)]
        facts = torch.stack(facts)
        with torch.autocast("cuda", torch.float16):
            told = net(views, torch.stack(sound), facts[..., :3] if which == 1 else facts)
        loss, won = _losses(told.float(), b)
        scaler.scale(loss / every).backward()
        running["loss"], running["won"] = running["loss"] + loss.item(), running["won"] + won.item()
        if n % every == 0:
            share = min(1, step / 200) * (0.5 + 0.5 * math.cos(math.pi * min(1, step / steps)))
            for part, rate in zip(learner.param_groups, (RATE_PICTURES, RATE_REST)):
                part["lr"] = rate * share
            scaler.unscale_(learner)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(learner)
            scaler.update()
            learner.zero_grad(set_to_none=True)
            step += 1
            keep = min(0.998, (step + 1) / (step + 20))
            for k, v in net.state_dict().items():
                if v.dtype.is_floating_point:
                    average[k].lerp_(v.detach(), 1 - keep)
        if n % 600 == 0:
            print(f"  {n} of {len(loader)}, {(time.time() - began) / 60:.0f} minutes, loss {running['loss'] / 600:.3f}, "
                  f"of the winner {running['won'] / 600:.3f}", flush=True)
            running.clear()
    torch.save(average, MODELS / f"point_watcher_{which}_{group}.pt")


# ------------------------------------------------------------------ using them
def pack(group, to):
    """Both networks of a group in one file, the way point_watcher.load reads them"""
    out = {}
    for which in (1, 2):
        for name, v in torch.load(MODELS / f"point_watcher_{which}_{group}.pt", map_location="cpu").items():
            out[f"{which}/{name}"] = v.numpy().astype(np.float16) if v.dtype.is_floating_point else v.numpy()
    np.savez(to, **out)
    print(f"wrote {to.name}: {to.stat().st_size / 1e6:.0f} MB")


def watch(group):
    pack(group, MODELS / f"point_watcher_{group}.npz")
    nets, known = pw.load(MODELS / f"point_watcher_{group}.npz"), pd.read_csv(RALLIES)
    for vid in GROUPS[int(group)]:
        k = known[(known.match == vid) & (known.kind != "cut")]
        kind = k.kind.str.split(" ", expand=True)
        events = pd.DataFrame(dict(rally_id=k.rally, frame=k.frame, event_type=kind[0], player_side=kind[1]))
        told = pw.watch(events, reader(vid), nets)
        told.round(4).to_csv(RUNS / vid / "watched.csv", index=False)
        won = k.groupby("rally").winner.first().reindex(told.rally_id).to_numpy()
        both = (told.watched_1 + told.watched_2).to_numpy()
        ok = pd.notna(won) & np.isfinite(both)
        print(f"{vid}: {((both > 0) == (won == 'near'))[ok].sum()} of {ok.sum()} winners right on their own", flush=True)


if __name__ == "__main__":
    job, args = sys.argv[1], sys.argv[2:]
    if job == "pictures":
        for v in args or sum(GROUPS, []):
            print(v, pictures(v), "pictures", flush=True)
    elif job == "learn":
        learn(int(args[0]), args[1])
    elif job == "watch":
        watch(args[0])
    elif job == "write":
        pack("all", pw.WEIGHTS)
