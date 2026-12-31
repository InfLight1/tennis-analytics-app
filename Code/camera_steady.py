"""Keep the court map right when the phone is bumped or sways during the match.

The court is marked on one frame. This follows the background (fences, trees, court lines) five times a second,
works out how the view moved since the marked frame, and moves ball and player pixels back to where they would
have been in the marked view. Everything after it can keep using the one court map.
"""
import json
import subprocess

import cv2
import numpy as np

W, H = 960, 540                    # the background is followed on a small grey copy
RATE = 5                           # looks per second (a phone on a fence sways about once a second)
TOP, BOTTOM = 0.10, 0.66           # background and far court; below is mostly players and shadows
MIN_POINTS = 45                    # background points that must agree on the move
REFRESH = 0.45                     # follow from a newer frame once fewer than this share of points survive
MAX_ERR_PX = 1.2
PROBE = np.float32([[200, 250], [480, 225], [750, 250], [480, 325]])      # typical court spots, for sizes of moves


def probe(video):
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=avg_frame_rate:format=duration", "-of", "json", str(video)],
                                  capture_output=True, text=True, check=True).stdout)
    a, b = j["streams"][0]["avg_frame_rate"].split("/")
    return float(a) / float(b), float(j["format"]["duration"])


def grey_frames(video, start=0.0, count=None, hwaccel=False):
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"] + (["-hwaccel", "cuda"] if hwaccel else [])
    cmd += (["-ss", f"{start:.3f}"] if start else []) + ["-i", str(video), "-an"]
    cmd += ["-vf", ("" if count else f"fps={RATE}:start_time=0,") + f"scale={W}:{H}:flags=area,format=gray"]
    cmd += (["-frames:v", str(count)] if count else []) + ["-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    while len(b := p.stdout.read(W * H)) == W * H:
        yield np.frombuffer(b, np.uint8).reshape(H, W)
    p.stdout.close()
    if p.wait():
        raise RuntimeError(f"ffmpeg stopped before the end of {video}")


def _move(M, pts):
    return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), M).reshape(-1, 2)


class CameraTrack:
    """Feed grey 960x540 frames in time order; `poses[i]` moves pixels of look i into the marked view (None = lost)."""

    def __init__(self, marked):
        self.clahe = cv2.createCLAHE(3.0, (8, 8))
        self.sift = cv2.SIFT_create(nfeatures=2500, contrastThreshold=0.02)
        self.mask = np.zeros((H, W), np.uint8)
        self.mask[round(H * TOP):round(H * BOTTOM)] = 255
        self.marked = self._key(self.clahe.apply(marked), np.eye(3))
        self.marked_sift = self.sift.detectAndCompute(self.marked[0], self.mask)
        self.key, self.last, self.poses = self.marked, None, []

    def _key(self, img, pose):
        pts = cv2.goodFeaturesToTrack(img, 500, 0.01, 9, mask=self.mask)
        return img, (np.zeros((0, 2), np.float32) if pts is None else pts.reshape(-1, 2)), pose

    def _follow(self, key, img, guess):
        """Pose of img from key's points; guess = pose expected for img. Returns (pose, share of points that agree)."""
        kimg, pts, kpose = key
        if len(pts) < MIN_POINTS:
            return None, 0.0
        start = np.float32(_move(np.linalg.inv(guess) @ kpose, pts))
        opt = dict(winSize=(21, 21), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(kimg, img, pts.reshape(-1, 1, 2), start.reshape(-1, 1, 2).copy(), None, **opt)
        r, ok2, _ = cv2.calcOpticalFlowPyrLK(img, kimg, q, pts.reshape(-1, 1, 2).copy(), None, **opt)
        good = (ok.ravel() > 0) & (ok2.ravel() > 0) & (np.linalg.norm(r.reshape(-1, 2) - pts, axis=1) < 1.0)
        if good.sum() < MIN_POINTS:
            return None, 0.0
        return self._fit(q.reshape(-1, 2)[good], pts[good], kpose, len(pts))

    def _fit(self, now, then, then_pose, total):
        M, mask = cv2.findHomography(now, then, cv2.RANSAC, MAX_ERR_PX)
        if M is None:
            return None, 0.0
        on = now[mask.ravel() > 0]
        if len(on) < MIN_POINTS or np.ptp(on[:, 0]) < W * 0.4 or np.ptp(on[:, 1]) < H * 0.12:
            return None, 0.0
        pose = then_pose @ M
        shape = _move(pose, PROBE) - PROBE                      # a real camera move shifts the court roughly as one piece
        if np.abs(shape - np.median(shape, axis=0)).max() > W * 0.06:
            return None, 0.0
        return pose / pose[2, 2], len(on) / total

    def _search(self, img):
        """Full match against the marked frame, for jumps too big to follow."""
        k, d = self.sift.detectAndCompute(img, self.mask)
        if d is None or len(d) < 8 or self.marked_sift[1] is None:
            return None, 0.0
        pairs = cv2.BFMatcher().knnMatch(d, self.marked_sift[1], k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.72 * p[1].distance]
        if len(good) < MIN_POINTS:
            return None, 0.0
        return self._fit(np.float32([k[g.queryIdx].pt for g in good]),
                         np.float32([self.marked_sift[0][g.trainIdx].pt for g in good]), np.eye(3), len(good))

    def add(self, grey):
        img = self.clahe.apply(grey)
        if self.last is None:                                    # start of the video, or the view was lost
            self.last, _ = self._search(img)
        guess = self.last if self.last is not None else np.eye(3)
        pose, share = self._follow(self.marked, img, guess)     # straight to the marked frame: no drift
        if share < REFRESH:
            p2, s2 = self._follow(self.key, img, guess)
            if s2 > share:
                pose, share = p2, s2
        if pose is None:
            pose, _ = self._search(img)
        if pose is not None and share < REFRESH:
            self.key = self._key(img, pose)
        if pose is not None:
            self.last = pose
        self.poses.append(pose)


def camera_path(video, marked_time, hwaccel=False):
    """(times, poses) at RATE looks a second. Streams the video, so length doesn't matter for memory."""
    track = CameraTrack(next(grey_frames(video, marked_time, 1)))
    for frame in grey_frames(video, hwaccel=hwaccel):
        track.add(frame)
    return np.arange(len(track.poses)) / RATE, track.poses


def save_path(path, times, poses):
    with open(path, "w") as f:
        json.dump({"times": [float(t) for t in times], "poses": [None if p is None else p.tolist() for p in poses]}, f)


def load_path(path):
    """(times, poses), or None when there is no camera path (older reports, or it couldn't be followed)."""
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    return np.array(d["times"]), [None if p is None else np.array(p) for p in d["poses"]]


def maps(frames, times, poses, fps, width, height):
    """One matrix per frame number: video pixels -> marked view (between looks, the court corners are interpolated)."""
    ok = np.array([p is not None for p in poses])
    corners = np.float32([[0, 0.35 * H], [W, 0.35 * H], [W, 0.8 * H], [0, 0.8 * H]])
    where = np.stack([_move(p, corners) for p in poses if p is not None])                 # (looks, 4, 2)
    at = np.asarray(frames) / fps
    track = np.stack([np.interp(at, times[ok], where[:, c, a]) for c in range(4) for a in range(2)], 1).reshape(-1, 4, 2)
    S = np.diag([W / width, H / height, 1.0])             # every shape of video is looked at as 960x540
    return np.stack([np.linalg.inv(S) @ cv2.getPerspectiveTransform(corners, np.float32(q)) @ S for q in track])


def to_marked_view(seconds, times, poses, width, height):
    """The matrix that moves the picture shown at `seconds` into the marked view, or None when the phone was lost then."""
    around = np.argsort(np.abs(np.asarray(times) - seconds))[:2]
    if any(poses[i] is None for i in around):
        return None
    return maps([seconds], np.asarray(times), poses, 1.0, width, height)[0]


def steady(df, times, poses, fps, width, height, undo=False):
    """Move boxes and centres (pixel_x/y, x1..y2) of a detections table into the marked view, frame by frame.
    undo=True goes back to the pixels of the video itself (to draw on it or cut players out of it)."""
    df = df.copy()
    if not len(df) or all(p is None for p in poses):
        return df
    frames = np.unique(df["frame"].to_numpy())
    moves = maps(frames, np.asarray(times), poses, fps, width, height)
    if undo:
        moves = np.linalg.inv(moves)
    T = moves[np.searchsorted(frames, df["frame"].to_numpy())]
    for x, y in (("pixel_x", "pixel_y"), ("x1", "y1"), ("x2", "y2")):
        v = df[[x, y]].to_numpy(float)
        p = np.einsum("nij,nj->ni", T, np.c_[v, np.ones(len(v))])
        df[x], df[y] = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
    return df
