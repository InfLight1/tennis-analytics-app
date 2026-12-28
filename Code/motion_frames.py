"""Three moments of video in one picture, for the motion ball model: blue = a moment before, green = the frame
itself, red = a moment after, each in grey. A moving ball leaves a coloured streak; things that stand still
(lights, posts, balls lying on court, painted lines) stay grey. ~1/30 s between moments at any frame rate."""
import itertools
from pathlib import Path
import queue
import threading

import cv2


def reads_motion(weights):
    """Motion models carry it in the file name (tennis_ball_motion.pt); the others read plain frames."""
    return "motion" in Path(str(weights)).stem


def step_of(fps):
    """Frames between the moments: 1 at 30 fps, 2 at 60 fps."""
    return max(1, int(round((fps or 30) / 30)))


def grey(frame):
    return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def motion_image(before, now, after):
    return cv2.merge([grey(before), grey(now), grey(after)])


def read_frames(cap, width, k):
    """(frame, what the ball model sees) per frame: the frame shrunk to `width`, and with k > 0 the motion
    picture of frames n-k, n, n+k (at the ends the nearest frame stands in)."""
    buf, nxt, n, ended = {}, 0, 0, False
    while True:
        while not ended and nxt <= n + k:
            ok, fr = cap.read()
            if not ok:
                ended = True
                break
            if width:
                fr = cv2.resize(fr, (width, int(round(fr.shape[0] * width / fr.shape[1]))), interpolation=cv2.INTER_AREA)
            buf[nxt] = fr, grey(fr) if k else None
            nxt += 1
        if n not in buf:
            return
        fr, now = buf[n]
        yield fr, (motion_image(buf[max(0, n - k)][1], now, buf[min(nxt - 1, n + k)][1]) if k else fr)
        buf.pop(n - k, None)   # the next frame needs n + 1 - k onwards
        n += 1


def in_groups(items, size=8):
    """Lists of `size` items (the last one shorter): the models are up to twice as fast on several pictures at once."""
    items = iter(items)
    while group := list(itertools.islice(items, size)):
        yield group


def read_ahead(items, size=8):
    """The same items in the same order, made on a second thread, so the video decodes while the GPU works."""
    q, done, stop = queue.Queue(size), object(), threading.Event()

    def put(x):
        while not stop.is_set():
            try:
                q.put(x, timeout=0.2)
                return
            except queue.Full:
                pass

    def fill():
        try:
            for x in items:
                put(x)
                if stop.is_set():
                    return
            put(done)
        except BaseException as e:   # shown to the reader, not lost on this thread
            put(e)

    worker = threading.Thread(target=fill, daemon=True)
    worker.start()
    try:
        while (x := q.get()) is not done:
            if isinstance(x, BaseException):
                raise x
            yield x
    finally:
        stop.set()
        worker.join(1)               # not for ever: when the program is ending after an error, the thread never gets to stop
