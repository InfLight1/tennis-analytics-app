"""Teach the two networks of Code/play_judge.py from tuning matches with a scoreboard: is a point being played, is this player hitting?

    python Training/train_play_judge.py look [vid ...]    the players' pictures -> exam_runs/<vid>/looks.npz (graphics card, minutes a match)
    python Training/train_play_judge.py                   learn, and write Code/play_judge.npz

Nobody labels anything. The app's own points say when somebody played (play_judge_hits.csv: its hits, and whether the winner
agreed with the scoreboard); the time well after a point that agreed is time without play. The labels are partly wrong, so it
learns twice: in the second round, points where the first networks (which never saw that match) see nobody playing are left out.
Every match is also judged by networks that never saw it -> exam_runs/<vid>/play.npz, which is what a fair test needs.
The numbers that squeeze the picture model's output (mean, sd, basis) are kept as they are in Code/play_judge.npz.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "Code"), str(ROOT / "Training")]
import ball_flight  # noqa: E402
import camera_steady  # noqa: E402
import play_judge  # noqa: E402
import score_with_pauses  # noqa: E402
from mask_overlays import MASKS, SV  # noqa: E402
from play_judge import HIT_AROUND, PER_SECOND, PLAY_AROUND, SLOTS  # noqa: E402
from run_exam_match import DOUBLES  # noqa: E402
from video_splits import SCOREBOARD, UNCUT  # noqa: E402

RUNS, HITS, MODEL = ROOT / "Training/exam_runs", Path(__file__).with_name("play_judge_hits.csv"), ROOT / "Models/dinov2_vits14.pt"
COURTS = json.loads((ROOT / "Training/auto_label_cache/courts.json").read_text()) if (ROOT / "Training/auto_label_cache/courts.json").exists() else {}
# The moment of the video its court was marked at, as a share of its length:
MARKED_AT = {**{v: COURTS.get(v, {}).get("at", 0.5) for v in UNCUT}, "XQ0P5aH3Kes": 0.2, "TCiGekz3NIA": 0.43333, "Zi5lvqmDCoM_s1": 0.4911}
# Where the scoreboard is, in fractions of the picture: a player in front of it must not give the answer away.
BOARDS = {**{v: [(0.09, 0.855, 0.40, 1)] for v in UNCUT}, **{v: [(0, 0.81, 0.40, 1)] for v in ("lGhyuHr3yek", "6yZtZLDnrpA", "YCRwTk-vIWs")},
          **{f"mAZ0_2fYReU_s{i}": [(0, 0.81, 0.40, 1)] for i in (1, 2, 3)}, "aICPp4iQeTY": [(0, 0, 0.31, 0.15)],
          "y5mLcMDKhA": [(0, 0.70, 0.38, 0.87)], "bls_gnuo6bQ": [(0, 0.77, 0.32, 0.95)], "Nt-0qipdSfk": [(0, 0.82, 0.22, 0.96)]}
WIDE, PLAYERS_LAYERS, EPOCHS, SEEDS, FOLDS = 64, 2, 4, 4, 7
EARLIER = 2                      # networks that learned from the first 30 recordings (play4, play5, hit4, hit5), kept: all together
                                 # 2,223 of 2,908 right winners, the four new ones alone 2,203, these two alone 2,199
QUIET_PER_HIT = 12                       # moments without a hit to learn from, for each one with
NOBODY, SURELY_NOBODY = -0.7, -1.7       # mean log odds of play over a "point" that was none


# ------------------------------------------------------------------ the pictures
def look(vid):
    """What every player looks like whenever a ball is about, as the app's detection step makes it."""
    import player_looks
    cv2.setNumThreads(2)
    video = RUNS / vid / "video_30fps_1080p.mp4"
    fps, _ = camera_steady.probe(video)
    boxes = pd.read_csv(RUNS / vid / "raw_players_1080p.csv").dropna()
    ball = pd.read_csv(RUNS / vid / "m3_1080/raw_ball.csv")
    ball = np.sort(ball.frame[ball.confidence > play_judge.BALL_CONFIDENCE].to_numpy())
    around = lambda f: np.diff(np.searchsorted(ball, [f - play_judge.BALL_WITHIN_S * fps, f + play_judge.BALL_WITHIN_S * fps]))[0]
    looks, cap, f = player_looks.Looks(MODEL, fps), cv2.VideoCapture(str(video)), 0
    at = {f: (g[["x1", "y1", "x2", "y2"]].to_numpy(float), g.track_id.to_numpy(int)) for f, g in boxes.groupby("frame")
          if play_judge.is_moment(f, fps) and around(f) >= play_judge.BALL_BOXES}
    while cap.grab():
        if f in at:
            frame = cap.retrieve()[1]
            for x1, y1, x2, y2 in BOARDS.get(vid) or MASKS.get(vid) or SV:
                frame[int(y1 * 1080):int(y2 * 1080), int(x1 * 1920):int(x2 * 1920)] = 114
            looks.add(frame, f, *at[f])
        f += 1
    np.savez_compressed(RUNS / vid / "looks.npz", **looks.table())
    return vid, len(at)


def inputs(vid):
    """What the networks read of one match, with each moment's second on the clock with the rests put back."""
    kept = RUNS / vid / "play_inputs.npz"
    if not kept.exists() or kept.stat().st_mtime < (RUNS / vid / "looks.npz").stat().st_mtime:
        m = score_with_pauses.load(vid, MARKED_AT.get(vid, 0.42), vid in DOUBLES, cut=vid not in UNCUT)
        balls, people = (d.assign(**{c: 2.0 * d[c] for c in ("x1", "y1", "x2", "y2")}) for d in (m.balls, m.people))
        people = people[~ball_flight.onlookers(people, m.cam, m.fps, vid in DOUBLES)]
        frames, x, there, xy = play_judge.inputs(m.looks, people, m.cam, m.fps, balls, vid in DOUBLES)
        np.savez_compressed(kept, frames=frames, x=x.astype(np.float16), there=there, xy=xy, later=m.later, fps=m.fps)
    with np.load(kept) as f:
        return dict(vid=vid, **{k: f[k] for k in f.files}, seconds=f["frames"] / float(f["fps"]))


# ------------------------------------------------------------------ what is known without anybody labelling
def labels(m, hits, first=None):
    """((moments,) 1 a point is on / 0 not / nan unknown, (moments, slots) 1 this player hits / 0 not / nan). first: the
    first round's log odds of play."""
    t, on, hit = m["seconds"], np.full(len(m["seconds"]), np.nan), np.full(m["there"].shape, np.nan)
    second = lambda frames: m["later"][np.clip(np.asarray(frames, int), 0, len(m["later"]) - 1)] / float(m["fps"])
    rallies = [(second(g.start.iloc[0]), second(g.end.iloc[0]), g.right.iloc[0], g.dropna(subset=["frame"])) for _, g in hits[hits.match == m["vid"]].groupby("rally")]
    rallies.sort(key=lambda r: r[0])
    known = []                                                   # (second, side, x, y, whether to learn from it)
    for i, (start, end, right, g) in enumerate(rallies):
        told = [(s, *row, not np.isnan(right) and (j < len(g) - 1 or j == 0))
                for j, (s, row) in enumerate(zip(second(g.frame), g[["side", "x", "y"]].itertuples(index=False)))]
        if np.isnan(right) or not len(g):
            known += told
            continue
        last = second(g.frame.iloc[-1])
        if first is not None:
            seen = first[(t >= start) & (t <= last + 0.15)]
            seen = seen.mean() if len(seen) else 0
            if seen < NOBODY:
                on[(t >= start) & (t <= end + 0.5)] = 0 if seen < SURELY_NOBODY else np.nan
                continue
        known += told
        on[(t >= start) & (t <= last + 0.15)] = 1
        if right:
            following = rallies[i + 1][0] if i + 1 < len(rallies) else end + 20
            on[(t >= max(end + 0.6, last + 0.8)) & (t <= min(following - 3, end + 12))] = 0
    if first is not None:
        on[((on == 0) & (first > 2)) | ((on == 1) & (first < -2))] = np.nan
    when = np.sort([k[0] for k in known])
    j = np.searchsorted(when, t)
    away = np.minimum(np.abs(t - when[np.clip(j, 0, len(when) - 1)]), np.abs(t - when[np.clip(j - 1, 0, len(when) - 1)]))
    hit[((on == 1) & (away > 0.3)) | (on == 0)] = 0
    for s, side, x, y, learn in known:
        slots = np.array([0, 1] if side == "near" else [2, 3])
        for i in np.flatnonzero(np.abs(t - s) <= 0.07) if learn else ():
            off = np.nan_to_num(np.hypot(*(m["xy"][i, slots] - (x, y)).T), nan=np.inf)
            if off.min() < 450:
                hit[i, slots[off.argmin()]] = 1
    hit[~m["there"]] = np.nan
    return on, hit


# ------------------------------------------------------------------ the networks
class Judge(nn.Module):
    """play_judge.network, to learn. The names of its parts are the names in play_judge.npz."""

    def __init__(self, numbers, moments):
        super().__init__()
        self.i, self.p, self.t = nn.Linear(numbers, WIDE), nn.Embedding(SLOTS, WIDE), nn.Embedding(moments, WIDE)
        layer = nn.TransformerEncoderLayer(WIDE, play_judge.HEADS, 2 * WIDE, 0.2, batch_first=True, norm_first=True)
        self.e = nn.TransformerEncoder(layer, PLAYERS_LAYERS, enable_nested_tensor=False)
        self.o = nn.Sequential(nn.LayerNorm(WIDE), nn.Linear(WIDE, 1))
        self.c = nn.Parameter(torch.zeros(1, 1, WIDE))

    def forward(self, x, there, slot):
        n = len(x)
        x = self.i(nn.functional.dropout(x, 0.2, self.training)) + self.p(slot)[:, :, None] + self.t.weight
        x = torch.cat([self.c.expand(n, 1, -1), x.reshape(n, -1, WIDE)], 1)
        hide = torch.cat([torch.zeros(n, 1, dtype=torch.bool, device=x.device), ~there.reshape(n, -1)], 1)
        return self.o(self.e(x, src_key_padding_mask=hide)[:, 0])[:, 0]


class Moments:
    """All matches together on the graphics card."""

    def __init__(self, matches, kind):
        start = np.cumsum([0] + [len(m["x"]) for m in matches])
        self.kind = kind
        around = [play_judge.around(m["seconds"], PLAY_AROUND if kind == "play" else HIT_AROUND) for m in matches]
        self.x, self.there, self.around = (torch.from_numpy(np.concatenate(a)).cuda() for a in (
            [m["x"].astype(np.float32) for m in matches], [m["there"] for m in matches], [np.where(a >= 0, a + s, -1) for a, s in zip(around, start)]))

    def get(self, i, who):
        w = self.around[i]
        inside, w = w >= 0, w.clamp(min=0)
        if self.kind == "play":
            return (self.x[w].permute(0, 2, 1, 3), (self.there[w] & inside[..., None]).permute(0, 2, 1),
                    torch.arange(SLOTS, device="cuda").expand(len(i), SLOTS))
        who = who[:, None]
        return self.x[w, who][:, None], (self.there[w, who] & inside)[:, None], who


def learn(data, i, who, y, seed, size=512):
    torch.manual_seed(seed)
    moments = data.around.shape[1]
    net = Judge(data.x.shape[-1], moments).cuda()
    weight = torch.where(y > 0, ((1 - y.mean()) / y.mean()).clamp(max=8.0), 1.0)
    steps = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
    pace = torch.optim.lr_scheduler.OneCycleLR(steps, 2e-3, total_steps=EPOCHS * (len(i) // size + 1))
    middle, now = moments // 2, torch.arange(moments, device="cuda")[None]
    for _ in range(EPOCHS):
        net.train()
        for b in torch.randperm(len(i), device="cuda").split(size):
            x, there, slot = data.get(i[b], who[b])
            there = there & (torch.rand(there.shape, device="cuda") > 0.15)
            # online videos are cut after points: a window that ends early must not mean anything
            r, k = torch.rand((len(b), 1), device="cuda"), torch.randint(0, middle, (len(b), 1), device="cuda")
            there = there & torch.where(r < 0.2, now <= middle + k, torch.where(r > 0.8, now >= middle - k, True))[:, None]
            if data.kind == "play":
                there = there & (torch.rand(there.shape[:2], device="cuda") > 0.1)[..., None]
            loss = nn.functional.binary_cross_entropy_with_logits(net(x, there, slot), y[b] * 0.96 + 0.02, reduction="none")
            steps.zero_grad()
            (loss * weight[b]).mean().backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            steps.step()
            pace.step()
    return net.eval()


def examples(y, kind, use):
    """(moment, slot, answer) of the matches to learn from"""
    i, who = np.nonzero(np.isfinite(y) & use[:, None])
    if kind == "hit":
        quiet = y[i, who] == 0
        keep = ~quiet | (np.random.default_rng(1).random(len(i)) < min(1, QUIET_PER_HIT * (~quiet).sum() / quiet.sum()))
        i, who = i[keep], who[keep]
    return (torch.from_numpy(a).cuda() for a in (i, who, y[i, who].astype(np.float32)))


def with_earlier(vid, frames, play, hit):
    """The answers together with those of the earlier networks that never saw this match, as the app averages them"""
    kept = RUNS / vid / "play_earlier.npz"
    if not kept.exists():
        return play, hit
    before = np.load(kept)
    assert (before["frames"] == frames).all()
    share = EARLIER / (EARLIER + SEEDS)
    return [(1 - share) * now + share * before[k] for now, k in ((play, "play"), (hit, "hit"))]


def told_apart(y, p):
    yes, no = p[y == 1], np.sort(p[y == 0])
    return (np.searchsorted(no, yes) + np.searchsorted(no, yes, "right")).mean() / 2 / len(no)


def one_round(matches, hits, first=None):
    """Every match judged by networks that learned from the others -> {vid: (play, hit)}"""
    answers = [labels(m, hits, None if first is None else first[m["vid"]][0]) for m in matches]
    group = np.array([m["vid"][:4] for m in matches])                                         # three videos of one match go together
    of = np.concatenate([np.full(len(m["x"]), k) for k, m in enumerate(matches)])
    out = []
    for kind, k in (("play", 0), ("hit", 1)):
        data, y = Moments(matches, kind), np.concatenate([a[k].reshape(len(a[k]), -1) for a in answers])
        said, there = np.full(y.shape, np.nan, np.float32), np.ones(y.shape, bool) if kind == "play" else np.concatenate([m["there"] for m in matches])
        for out_now in np.array_split(np.random.default_rng(0).permutation(np.unique(group)), FOLDS):
            test = np.isin(group[of], out_now)
            i, who, answer = examples(y, kind, ~test)
            nets = [learn(data, i, who, answer, seed) for seed in range(SEEDS)]
            a, b = np.nonzero(there & test[:, None])
            said[a, b] = asked(nets, data, a, b)
        known = np.isfinite(y)
        print(f"  {kind}: told apart {told_apart(y[known], said[known]):.3f} on matches never seen, {known.sum()} moments", flush=True)
        out.append(said)
    return {m["vid"]: (out[0][of == k, 0], out[1][of == k]) for k, m in enumerate(matches)}


def asked(nets, data, i, who):
    i, who = torch.from_numpy(i).cuda(), torch.from_numpy(who).cuda()
    with torch.inference_mode():
        return np.mean([torch.cat([net(*data.get(a, b)) for a, b in zip(i.split(4096), who.split(4096))]).cpu().numpy() for net in nets], 0)


def main():
    hits = pd.read_csv(HITS)
    with ProcessPoolExecutor(5) as side_by_side:
        matches = list(side_by_side.map(inputs, [v for v, use in SCOREBOARD.items() if v in set(hits.match)]))
    print(f"{len(matches)} matches, {sum(len(m['x']) for m in matches)} moments")
    first = one_round(matches, hits)
    for m, (play, hit) in zip(matches, one_round(matches, hits, first).values()):
        play, hit = with_earlier(m["vid"], m["frames"], play, hit)
        np.savez(RUNS / m["vid"] / "play.npz", frames=m["frames"], play=play, hit=hit)
    answers = [labels(m, hits, first[m["vid"]][0]) for m in matches]
    made_now = tuple(f"{kind}{seed}/" for kind in ("play", "hit") for seed in range(SEEDS))
    kept = {k: v for k, v in play_judge._weights().items() if not k.startswith(made_now)}
    for kind, k in (("play", 0), ("hit", 1)):
        y = np.concatenate([a[k].reshape(len(a[k]), -1) for a in answers])
        data, known = Moments(matches, kind), list(examples(y, kind, np.ones(len(y), bool)))
        for seed in range(SEEDS):
            kept |= {f"{kind}{seed}/{k}": v.cpu().numpy() for k, v in learn(data, *known, seed).state_dict().items()}
    np.savez_compressed(play_judge.WEIGHTS, **kept)
    print(f"wrote {play_judge.WEIGHTS.name}, {play_judge.WEIGHTS.stat().st_size // 1024} KB")


if __name__ == "__main__":
    if sys.argv[1:2] == ["look"]:
        with ProcessPoolExecutor(4) as side_by_side:
            for done in side_by_side.map(look, sys.argv[2:] or [v for v in SCOREBOARD if not (RUNS / v / "looks.npz").exists()]):
                print(*done, flush=True)
    else:
        main()
