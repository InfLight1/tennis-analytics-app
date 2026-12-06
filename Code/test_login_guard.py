"""Checks login_guard.py. Run: python test_login_guard.py (from Code/)"""

from login_guard import LoginGuard, wait_message


def check(ok, msg):
    print(("PASS  " if ok else "FAIL  ") + msg)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    now = [1000.0]
    g = LoginGuard(3, window=60, clock=lambda: now[0])
    for _ in range(2):
        g.fail("user:sam")
    check(g.wait_seconds("user:sam") == 0, "under the limit: allowed")
    g.fail("user:sam")
    check(g.wait_seconds("user:sam") > 0, "at the limit: told to wait")
    check(g.wait_seconds("user:rudra") == 0, "other usernames unaffected")
    now[0] += 61
    check(g.wait_seconds("user:sam") == 0, "allowed again once the window passes")
    for _ in range(3):
        g.fail("user:sam")
    g.clear("user:sam")
    check(g.wait_seconds("user:sam") == 0, "a right password clears the count")
    check(wait_message(30) == "Too many tries. Wait 1 minute and try again.", "message rounds up to 1 minute")
    check(wait_message(600) == "Too many tries. Wait 10 minutes and try again.", "message in minutes")
    print("all login guard checks passed")
