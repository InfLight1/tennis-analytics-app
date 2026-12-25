"""Stress shared records locally through the real worker body and in-memory stores."""
import concurrent.futures
import copy
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import accounts
import modal_app
import usage_limits


class SlowStore(dict):
    """Simulate independent returned objects and a delay between read and write."""
    def get(self, key, default=None):
        result = copy.deepcopy(super().get(key, default))
        time.sleep(0.002)
        return result

    def __getitem__(self, key):
        result = copy.deepcopy(super().__getitem__(key))
        time.sleep(0.002)
        return result


def together(count, fn):
    start = threading.Barrier(count, timeout=20)

    def run(i):
        start.wait()
        return fn(i)

    with concurrent.futures.ThreadPoolExecutor(count) as pool:
        return list(pool.map(run, range(count)))


class SharedUpdates(unittest.TestCase):
    def test_calibration_never_sees_half_joined_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "video.mp4"
            parts = Path(tmp) / "parts"
            parts.mkdir()
            (parts / "000000.part").write_bytes(b"ab")
            (parts / "000001.part").write_bytes(b"cd")
            with self.assertRaises(RuntimeError):
                modal_app._prepare_upload(parts, dest, 7)
            self.assertFalse(dest.exists())
            with patch.object(modal_app, "_video_minutes", return_value=modal_app.MAX_VIDEO_MINUTES+2), \
                    patch.object(modal_app, "_to_video", return_value=(0, 0)), self.assertRaises(RuntimeError):
                modal_app._prepare_upload(parts, dest, 4)      # too long, and can't be shortened
            self.assertFalse(dest.exists())

            def check_pending(path):
                self.assertFalse(dest.exists())
                self.assertEqual(Path(path).read_bytes(), b"abcd")
                return 10

            with patch.object(modal_app, "_video_minutes", side_effect=check_pending):
                self.assertEqual(modal_app._prepare_upload(parts, dest, 4), (4, 10))
            self.assertEqual(dest.read_bytes(), b"abcd")
            self.assertEqual(len(list(Path(tmp).glob("*.joining.mp4"))), 0)

    def test_failed_dispatch_can_be_retried_once(self):
        for failure in ("write", "spawn"):
            store = {}
            task = Mock()
            with self.subTest(failure=failure), patch.object(modal_app, "_dispatches", return_value=store), \
                    patch.object(modal_app, "_write_status") as write:
                def submit(_):
                    return modal_app._submit_once("j", "assembly", "preparing", "Joining", task, 4)

                target = write if failure == "write" else task.spawn
                target.side_effect = OSError("unavailable")
                with self.assertRaises(OSError):
                    submit(0)
                self.assertFalse(modal_app._submitted("j", "assembly"))
                target.side_effect = None
                task.reset_mock()
                self.assertEqual(sum(together(20, submit)), 1)
                task.spawn.assert_called_once_with("j", 4)
                self.assertTrue(modal_app._submitted("j", "assembly"))
                self.assertFalse(modal_app._submitted("j", "analysis"))

    def test_piece_count_alone_is_insufficient(self):
        valid = modal_app._contiguous_parts
        self.assertTrue(valid(["000000.part", "000001.part"], 2))
        self.assertFalse(valid(["000000.part", "000002.part"], 2))
        self.assertFalse(valid(["000001.part", "000002.part"], 2))
        self.assertFalse(valid([], 0))

    def test_parallel_mutations(self):
        for writer in (None, modal_app.shared_update.local):
            with self.subTest(remote_body=bool(writer)):
                data = SlowStore({"team:t": {"players": []}})
                usage = SlowStore()
                stores = {"advantage-accounts": data, "advantage-usage": usage}
                def db():
                    return accounts.Accounts(data, writer=writer)

                def limit():
                    return usage_limits.UsageLimits(usage, per_day=5, per_player_day=2, writer=writer)

                with patch.object(modal_app.modal.Dict, "from_name", side_effect=lambda name, **kw: stores[name]):
                    together(20, lambda i: db().claim("player", str(i), "player_1"))
                    self.assertEqual({x["job_id"] for x in db().claims("player")}, set(map(str, range(20))))
                    together(20, lambda i: db().set_result("player", str(i), "win"))
                    together(20, lambda i: db().claim("player", str(i), "player_2"))
                    jobs = db().claims("player")
                    self.assertEqual(len(jobs), 20)
                    self.assertTrue(all(j["result"] == "win" and j["slot"] == "player_2" for j in jobs))
                    together(30, lambda i: db().add_player("t", f"player{i % 15}"))
                    self.assertEqual(sorted(data["team:t"]["players"]), sorted(f"player{i}" for i in range(15)))
                    allowed = together(20, lambda i: limit().try_start(str(i), "player", "day")[0])
                    self.assertEqual(sum(allowed), 2)
                    together(10, lambda i: limit().try_start("retry", "coach", "day"))
                    self.assertEqual(limit().today("day")["total"], 3)
                    allowed = together(20, lambda i: limit().try_start(f"m{i}", f"u{i}", "day")[0])
                    self.assertEqual(sum(allowed), 2)
                    self.assertEqual(limit().today("day")["total"], 5)


if __name__ == "__main__":
    unittest.main()
