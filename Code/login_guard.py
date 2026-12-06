"""
login_guard.py

Slows down guessing (2026-12-05): after too many wrong passwords, passcodes or
team codes, that username or network is told to wait before trying again.

Kept in memory on the web server. The site runs one always-on copy, so one copy
sees nearly every attempt; a restart forgets the counts, which is fine for this.

Per-network limits are loose on purpose: a whole school team can share one Wi-Fi
address, and a few typos each must not lock everyone out. Signed-in requests are
never counted or blocked.

LoginGuard(max_fails, window).wait_seconds(key) -> 0 when allowed
.fail(key), .clear(key)
"""

import threading
import time

USER_MAX_FAILS = 8       # per username, per window
NETWORK_MAX_FAILS = 30   # per network address, per window
WINDOW_SECONDS = 15 * 60


class LoginGuard:
    def __init__(self, max_fails, window=WINDOW_SECONDS, clock=time.time):
        self.max_fails = max_fails
        self.window = window
        self.clock = clock
        self._fails = {}
        self._lock = threading.Lock()

    def _recent(self, key, now):
        times = [t for t in self._fails.get(key, []) if now - t < self.window]
        if times:
            self._fails[key] = times
        else:
            self._fails.pop(key, None)
        return times

    def wait_seconds(self, key):
        """0 if this key may try now, else how long until its oldest failure expires."""
        now = self.clock()
        with self._lock:
            times = self._recent(key, now)
            if len(times) < self.max_fails:
                return 0
            return max(1, int(times[0] + self.window - now) + 1)

    def fail(self, key):
        now = self.clock()
        with self._lock:
            self._recent(key, now)
            self._fails.setdefault(key, []).append(now)

    def clear(self, key):
        with self._lock:
            self._fails.pop(key, None)


def wait_message(seconds):
    minutes = max(1, round(seconds / 60))
    return f"Too many tries. Wait {minutes} minute{'s' if minutes != 1 else ''} and try again."
