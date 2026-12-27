"""One fixed camera from the court homography (+ optional refinement on painted lines and the net).

Court frame used here: X along the court (cm, 0 near baseline .. 2377), Y as in the app's court
(0..823 singles), Z UP. That frame is left handed, so OpenCV gets (X, Y, -Z) internally.
Pixels are the video's own pixels (3840x2160 for the runs). H maps court cm -> 1920x1080 px.
"""
import numpy as np
import cv2
from scipy.optimize import least_squares

NET_X = 1188.5
POST_H, MID_H = 107.0, 91.4
STICK_Y = (-91.4, 914.4)      # singles sticks; tape stays at 107 out to the doubles posts


def net_height(y):
    t = np.clip(np.abs(np.asarray(y, float) - 411.5) / (411.5 - STICK_Y[0]), 0, 1)
    return MID_H + (POST_H - MID_H) * t ** 2


LINES = [  # (start, end) on the ground plane
    ((0, -137), (0, 960)), ((2377, -137), (2377, 960)),
    ((0, -137), (2377, -137)), ((0, 960), (2377, 960)),
    ((0, 0), (2377, 0)), ((0, 823), (2377, 823)),
    ((548.5, 0), (548.5, 823)), ((1828.5, 0), (1828.5, 823)),
    ((548.5, 411.5), (1828.5, 411.5)),
]


class Camera:
    def __init__(self, f, rvec, tvec, k1, k2, size):
        self.f, self.k1, self.k2 = float(f), float(k1), float(k2)
        self.rvec = np.asarray(rvec, float).reshape(3)
        self.tvec = np.asarray(tvec, float).reshape(3)
        self.size = size
        self.c = np.array([size[0] / 2.0, size[1] / 2.0])
        self.R = cv2.Rodrigues(self.rvec)[0]
        c = -self.R.T @ self.tvec
        self.pos = np.array([c[0], c[1], -c[2]])          # camera position in court frame, Z up

    def project(self, P):
        """(N,3) court points -> (N,2) pixels, and depth."""
        Q = np.asarray(P, float) * (1.0, 1.0, -1.0)
        C = Q @ self.R.T + self.tvec
        z = np.maximum(C[:, 2], 1.0)
        x, y = C[:, 0] / z, C[:, 1] / z
        r2 = np.minimum(x * x + y * y, 4.0)
        d = 1 + self.k1 * r2 + self.k2 * r2 * r2
        return np.stack([self.f * d * x + self.c[0], self.f * d * y + self.c[1]], 1), C[:, 2]

    def rays(self, px):
        """(N,2) pixels -> unit ray directions from self.pos, court frame."""
        q = (np.asarray(px, float) - self.c) / self.f
        u = q.copy()
        for _ in range(8):
            r2 = (u * u).sum(1, keepdims=True)
            u = q / (1 + self.k1 * r2 + self.k2 * r2 * r2)
        d = np.c_[u, np.ones(len(u))] @ self.R      # camera -> (X,Y,-Z)
        d[:, 2] *= -1
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def ground(self, px, z=0.0):
        """Pixel -> (X,Y) on the plane Z=z; nan above the horizon."""
        d = self.rays(px)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (z - self.pos[2]) / d[:, 2]
        p = self.pos + d * t[:, None]
        p[~(t > 0)] = np.nan
        return p[:, :2]

    def params(self):
        return np.r_[self.f, self.rvec, self.tvec, self.k1, self.k2]

    def describe(self):
        return (f"f={self.f:.0f}px ({np.degrees(2 * np.arctan(self.size[0] / 2 / self.f)):.0f} deg wide), "
                f"k1={self.k1:+.4f} k2={self.k2:+.4f}, camera at X={self.pos[0]:.0f} Y={self.pos[1]:.0f} "
                f"height={self.pos[2]:.0f} cm")


def _H_full(H, size):
    s = size[0] / 1920.0
    return np.diag([s, s, 1.0]) @ np.asarray(H, float)


def from_homography(H, size):
    """Focal length and pose from the court plane alone (square pixels, centred principal point)."""
    Hf = _H_full(H, size)
    T = np.array([[1, 0, -size[0] / 2], [0, 1, -size[1] / 2], [0, 0, 1.0]])
    G = T @ Hf
    g1, g2 = G[:, 0], G[:, 1]
    # r1.r2 = 0 and |r1| = |r2| are linear in w = 1/f^2
    A = np.array([g1[0] * g2[0] + g1[1] * g2[1], g1[0] ** 2 + g1[1] ** 2 - g2[0] ** 2 - g2[1] ** 2])
    b = -np.array([g1[2] * g2[2], g1[2] ** 2 - g2[2] ** 2])
    w = float(A @ b / (A @ A))
    f = 1 / np.sqrt(w) if w > 0 else size[0] * 0.5
    # pose by PnP on a ground grid projected through H
    X, Y = np.meshgrid(np.linspace(0, 2377, 9), np.linspace(-137, 960, 7))
    P = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)]
    q = np.c_[P[:, :2], np.ones(len(P))] @ Hf.T
    px = q[:, :2] / q[:, 2:]

    def res(p):
        return (Camera(p[0], p[1:4], p[4:7], 0, 0, size).project(P)[0] - px).ravel()

    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])
    Kih = np.linalg.inv(K) @ Hf
    lam = 1 / np.linalg.norm(Kih[:, 0])
    if (Kih[:, 2] * lam)[2] < 0:
        lam = -lam
    r1, r2, t = Kih[:, 0] * lam, Kih[:, 1] * lam, Kih[:, 2] * lam
    U, _, Vt = np.linalg.svd(np.stack([r1, r2, np.cross(r1, r2)], 1))
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    p0 = np.r_[f, cv2.Rodrigues(R)[0].ravel(), t]
    sol = least_squares(res, p0, x_scale=[100, .05, .05, .05, 50, 50, 50], loss="soft_l1", f_scale=3)
    cam = Camera(sol.x[0], sol.x[1:4], sol.x[4:7], 0, 0, size)
    cam.rms_h = float(np.sqrt(np.mean(res(sol.x) ** 2) * 2))
    return cam


# ---------------------------------------------------------------- refinement on the image
def _ridge(gray, p, n, half, width):
    """Sub-pixel offset of the bright thin stripe along normal n near p, or None."""
    s = np.arange(-half - width, half + width + 1.0)
    m = (p[None] + s[:, None] * n[None]).astype(np.float32)
    if m[:, 0].min() < 1 or m[:, 1].min() < 1 or m[:, 0].max() > gray.shape[1] - 2 or m[:, 1].max() > gray.shape[0] - 2:
        return None
    v = cv2.remap(gray, m[:, 0:1], m[:, 1:2], cv2.INTER_LINEAR)[:, 0].astype(float)
    k = np.ones((2 * width + 1, 1), np.uint8)
    top = v - cv2.morphologyEx(v.astype(np.float32)[:, None], cv2.MORPH_OPEN, k)[:, 0]
    top[:width] = top[-width:] = 0
    peaks = [i for i in range(1, len(v) - 1) if top[i] > 25 and top[i] >= top[i - 1] and top[i] >= top[i + 1]]
    if not peaks:
        return None
    i = min(peaks, key=lambda i: abs(s[i]))
    lo, hi = i, i
    while lo > 0 and top[lo - 1] > 0.5 * top[i]:
        lo -= 1
    while hi < len(v) - 1 and top[hi + 1] > 0.5 * top[i]:
        hi += 1
    return float((s[lo:hi + 1] * top[lo:hi + 1]).sum() / top[lo:hi + 1].sum())


def _samples(gray, cam, P, half, width, mask):
    px, z = cam.project(P)
    out = []
    for i in range(1, len(P) - 1):
        if z[i] <= 1:
            continue
        t = px[i + 1] - px[i - 1]
        t /= np.linalg.norm(t) + 1e-9
        n = np.array([-t[1], t[0]])
        o = _ridge(gray, px[i], n, half, width)
        if o is None:
            continue
        q = px[i] + o * n
        if any(x1 <= q[0] <= x2 and y1 <= q[1] <= y2 for x1, y1, x2, y2 in mask):
            continue
        out.append((i, q))
    return out


def _curves():
    C = []
    for a, b in LINES:
        t = np.linspace(0, 1, 80)[:, None]
        C.append(("line", np.c_[np.array(a) + t * (np.array(b) - np.array(a)), np.zeros(80)]))
    y = np.linspace(STICK_Y[0] + 5, STICK_Y[1] - 5, 90)
    C.append(("net", np.c_[np.full(90, NET_X), y, net_height(y) - 3]))   # tape is ~5 cm, centre below its top
    return C


def refine(cam, image, mask=(), use_net=True, verbose=False):
    """Refit focal length, pose and lens terms so painted lines and the net tape project onto themselves."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    stats = {}
    # near court first (the saved court is best there), then walk outwards with the improving camera
    plan = ((700, 40, 0), (900, 30, 0), (1300, 30, 45), (1900, 30, 30), (2500, 24, 24), (2500, 14, 16),
            (2500, 9, 10), (2500, 7, 8))
    for it, (xmax, half, hn) in enumerate(plan):
        data = []
        for kind, P in _curves():
            if kind == "net" and (not use_net or not hn):
                continue
            s = _samples(gray, cam, P, hn if kind == "net" else half, 9, mask)
            for i, q in s:
                if kind == "line" and P[i, 0] > xmax:
                    continue
                data.append((kind, P[i - 1], P[i + 1], P[i], q))
        if not data:                             # no line to be seen anywhere
            break
        kinds = np.array([d[0] for d in data])
        A, B, M = (np.array([d[j] for d in data], float) for j in (1, 2, 3))
        Q = np.array([d[4] for d in data])
        nl = (kinds == "line").sum()
        w = np.where(kinds == "net", min(3.0, np.sqrt(nl / max((kinds == "net").sum(), 1))), 1.0)

        def dist(p):
            c = Camera(p[0], p[1:4], p[4:7], p[7], p[8], cam.size)
            a, b, m = c.project(A)[0], c.project(B)[0], c.project(M)[0]
            t = b - a
            t /= np.linalg.norm(t, axis=1, keepdims=True)
            return (Q[:, 0] - m[:, 0]) * -t[:, 1] + (Q[:, 1] - m[:, 1]) * t[:, 0]

        def res(p):
            return np.r_[dist(p) * w, p[7] * 100, p[8] * 300]     # weak pull to an ideal lens

        sol = least_squares(res, cam.params(), loss="cauchy", f_scale=4.0 if it < 5 else 2.0,
                            x_scale=[100, .02, .02, .02, 20, 20, 20, .02, .01])
        p = sol.x
        cam = Camera(p[0], p[1:4], p[4:7], p[7], p[8], cam.size)
        d = dist(p)
        for k in ("line", "net"):
            e = np.abs(d[kinds == k])
            if len(e):
                stats[k] = dict(n=len(e), median=float(np.median(e)), rms_in=float(np.sqrt(np.mean(e[e < 8] ** 2))),
                                within3=float((e < 3).mean()))
        if verbose:
            print(it, cam.describe(), stats)
    cam.stats = stats
    return cam


def overlay(cam, image):
    im = image.copy()
    for kind, P in _curves():
        if kind == "net":
            P = P.copy()
            P[:, 2] += 3
        px = cam.project(P)[0].astype(int)
        cv2.polylines(im, [px], False, (0, 0, 255) if kind == "line" else (0, 255, 255), 2)
    for y in (-228.4, -91.4, 411.5, 914.4, 1051.4):
        px = cam.project([[NET_X, y, 0], [NET_X, y, float(net_height(y))]])[0].astype(int)
        cv2.line(im, tuple(px[0]), tuple(px[1]), (255, 0, 255), 2)
    return im


# ---------------------------------------------------------------- search when the saved court is badly wrong
def _ridge_map(gray):
    top = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    return cv2.distanceTransform((top < 22).astype(np.uint8), cv2.DIST_L2, 3)


def _net_map(gray):
    top = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 21)))
    m = (top > 35).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, 15), np.uint8))       # long, roughly level stripes
    return cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)


def search(cam0, image, starts=250, keep=8, seed=0):
    """Global search: many plausible phone placements, scored by how well lines and tape land on bright stripes."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    DL, DN = _ridge_map(gray).astype(np.float32), _net_map(gray).astype(np.float32)
    curves = _curves()
    PL = np.concatenate([P[::2] for k, P in curves if k == "line"])
    PN = curves[-1][1][::2].copy()
    W, Hh = cam0.size

    def look(D, P, cam, trunc):
        px, z = cam.project(P)
        v = np.full(len(P), float(trunc))
        ok = (z > 50) & (px[:, 0] > 1) & (px[:, 0] < W - 2) & (px[:, 1] > 1) & (px[:, 1] < Hh - 2)
        if ok.any():
            m = px[ok].astype(np.float32)
            v[ok] = np.minimum(cv2.remap(D, m[:, :1].copy(), m[:, 1:].copy(), cv2.INTER_LINEAR).ravel(), trunc)
        return v

    def res(p, trunc):
        c = Camera(p[0], p[1:4], p[4:7], p[7], p[8], cam0.size)
        return np.r_[look(DL, PL, c, trunc), 2.0 * look(DN, PN, c, trunc), p[7] * 100, p[8] * 300]

    def make(f, X, Y, Z, u, v):
        """Camera at (X,Y,Z), no roll, with court point (0,411) at pixel (u,v)."""
        d = np.array([X * -1.0, 411.5 - Y, -Z])          # court frame
        d = np.array([d[0], d[1], -d[2]]) / np.linalg.norm(d)      # cv frame (Z down)
        yaw = np.arctan2(d[1], d[0]) - np.arctan2((u - W / 2) / f, 1)
        pitch = np.arctan2(d[2], np.hypot(d[0], d[1])) - np.arctan2((v - Hh / 2) / f, 1)
        fwd = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
        right = np.array([-np.sin(yaw), np.cos(yaw), 0])
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd])
        C = np.array([X, Y, -Z], float)
        return Camera(f, cv2.Rodrigues(R)[0], -R @ C, 0, 0, cam0.size)

    rng = np.random.default_rng(seed)
    mid = cam0.project([[0, 411.5, 0]])[0][0]
    cands = [cam0]
    for _ in range(starts * 20):
        cands.append(make(W * rng.uniform(0.3, 0.75), -rng.uniform(250, 900), 411.5 + rng.uniform(-250, 250),
                          rng.uniform(130, 350), mid[0] + rng.normal(0, 60), mid[1] + rng.normal(0, 40)))
    score = [res(c.params(), 40).mean() for c in cands]
    best = [cands[i] for i in np.argsort(score)[:starts // 5]] + [cam0]
    out = []
    for trunc, n in ((40, len(best)), (16, keep), (6, 3)):
        sols = []
        for c in best[:n] if trunc == 40 else [c for _, c in out[:n]]:
            s = least_squares(res, c.params(), args=(trunc,), loss="soft_l1", f_scale=trunc / 4, max_nfev=60,
                              x_scale=[100, .03, .03, .03, 30, 30, 30, .02, .01], diff_step=1e-6)
            c = Camera(s.x[0], s.x[1:4], s.x[4:7], s.x[7], s.x[8], cam0.size)
            sols.append((res(c.params(), 8)[:-2].mean(), c))
        out = sorted(sols, key=lambda t: t[0])
    return out[0][1]


def coverage(cam, image):
    """Share of the model court and tape that lies on a bright stripe (both matter: a wrong fit misses one)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    out = []
    curves = _curves()
    for D, P in ((_ridge_map(gray), np.concatenate([P for k, P in curves if k == "line"])),
                 (_net_map(gray), curves[-1][1])):
        px, z = cam.project(P)
        ok = (z > 50) & (px[:, 0] > 1) & (px[:, 0] < cam.size[0] - 2) & (px[:, 1] > 1) & (px[:, 1] < cam.size[1] - 2)
        q = px[ok].astype(int)
        out.append(float((D[q[:, 1], q[:, 0]] < 3).sum()) / len(P))
    return 0.6 * out[0] + 0.4 * out[1]


def calibrate(H, size, image=None, mask=(), searches=3):
    """Camera from the saved court, sharpened on the picture when one is given. cam.coverage says how well it fits.
    searches: how often to look for it all over again (10 s each) while it doesn't fit well."""
    cam = from_homography(H, size)
    cam.stats, cam.coverage = {}, None
    if image is None:
        return cam
    best = refine(cam, image, mask)
    best.coverage = coverage(best, image)
    for seed in range(searches):
        if best.coverage > 0.8:
            break
        alt = refine(search(cam, image, seed=seed), image, mask)
        alt.coverage = coverage(alt, image)
        if alt.coverage > best.coverage:
            best = alt
    return best
