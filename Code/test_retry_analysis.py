"""A match whose analysis failed: plain words for the player, "Try again" without a new upload, and no endless tries.

The real web app, locally; nothing is sent to Modal. Run from the repository root: python Code/test_retry_analysis.py
"""
import asyncio
import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

JOB = "abcdef123456"


async def exercise(local):
    m, started = local.modal_app, []
    db = local.accounts.Accounts(local._store)
    local.accounts.PW_ROUNDS = 1000
    _, team = db.create_team("Practice", "coach", "offline1", "Coach")
    for name in ("owner", "other"):
        db.join_team(team["code"], name, "offline1", name.title())
    db.set_owner(JOB, "owner")
    mine, theirs = ({"x-session": db.new_session(n)} for n in ("owner", "other"))
    paths = m._job_paths(JOB)
    Path(paths["video_path"]).parent.mkdir(parents=True)
    for key in ("video_path", "matrix_path"):
        Path(paths[key]).write_bytes(b"x")

    def put(**status):
        Path(paths["job_dir"], "status.json").write_text(json.dumps(status))

    def broken(*_):
        raise RuntimeError("CUDA error on /data/jobs")

    with patch.object(m, "run_full_job_remote", SimpleNamespace(spawn=lambda job, *_: started.append(job),
                                                                local=m.run_full_job_remote.local)), \
         patch.object(m, "to_pipeline_fps_remote", SimpleNamespace(remote=broken)), \
         patch.object(m, "_alert_players", lambda *a: None):
        def fail():
            try:
                m.run_full_job_remote.local(JOB, "ball", "players")
            except RuntimeError:
                pass
        transport = httpx.ASGITransport(app=m.web_app.get_raw_f()())
        async with httpx.AsyncClient(transport=transport, base_url="http://local.test") as client:
            async def status():
                return (await client.get(f"/api/status/{JOB}", headers=mine)).json()

            async def retry(who):
                return (await client.post(f"/api/job/{JOB}/retry", headers=who)).status_code

            m._queue_analysis(JOB)
            fail()
            st = await status()
            assert st["stage"] == "error" and st["can_retry"], st
            assert "CUDA" not in str(st), "the technical reason stays on the server"
            assert "CUDA" in Path(paths["job_dir"], "status.json").read_text()
            assert await retry(theirs) == 403 and len(started) == 1
            assert await retry(mine) == 200 and len(started) == 2
            assert await retry(mine) == 200 and len(started) == 2, "a second tap starts nothing"
            assert not m._queue_analysis(JOB) and len(started) == 2, "marking the court again doesn't start a second run beside it"
            st = await status()
            assert st["stage"] == "queued" and not st["can_retry"], st
            fail()
            assert await retry(mine) == 200 and len(started) == 3
            fail()
            assert not (await status())["can_retry"] and await retry(mine) == 409 and len(started) == 3, "three tries at most"

            # cut off by the cloud: it never got to say it failed
            put(stage="detecting", tries=1, analysis_failed=False, stage_times={"detecting": time.time() - 60})
            assert (await status())["stage"] == "detecting"
            put(stage="detecting", analysis_failed=False, stage_times={"detecting": time.time() - 6 * 3600})
            st = await status()
            assert st["stage"] == "error" and st["can_retry"], st
            assert await retry(mine) == 200 and len(started) == 4 and (await status())["stage"] == "queued"

            # a match that failed long ago and is started again doesn't count as stuck
            m._dispatches().pop(f"analysis:{JOB}", None)
            long_ago = time.time() - 9 * 3600
            put(stage="error", analysis_failed=True, tries=3, stage_times={"queued": long_ago, "detecting": long_ago, "error": long_ago})
            m._queue_analysis(JOB)
            st = await status()
            assert st["stage"] == "queued" and list(st["stage_times"]) == ["queued"] and st["tries"] == 1, st

            # a video that never came together: nothing to try again with, and no technical words
            put(stage="error", message="x", detail="ffmpeg: moov atom not found", analysis_failed=False)
            st = await status()
            assert not st["can_retry"] and st["message"] == m.JOIN_FAILED and "moov" not in str(st), st
            # ... and one from before failures were noted down
            put(stage="error", message="KeyError: 'x'")
            st = await status()
            assert st["can_retry"] and "KeyError" not in str(st), st
            for stage, now in (("preparing", "error"), ("calibrating", "uploaded")):
                put(stage=stage, stage_times={stage: time.time() - 7200})
                assert (await status())["stage"] == now, stage

            # the dashboard names every upload that isn't among the player's matches yet
            async def waiting(who=mine):
                return [w["state"] for w in (await client.get("/api/progress", headers=who)).json()["waiting"]]

            assert await waiting(theirs) == []
            for stage, extra, state in (("error", {"analysis_failed": True, "tries": 1}, "failed"), ("error", {"analysis_failed": True, "tries": 3}, "lost"),
                                        ("error", {"analysis_failed": False}, "lost")):
                put(stage=stage, stage_times={stage: time.time() - 60}, **extra)
                assert await waiting() == [state], (stage, extra)
            for stage, state in (("queued", ["working"]), ("uploaded", ["unmarked"]), ("recording", [])):
                put(stage=stage, stage_times={stage: time.time() - 60})
                assert await waiting() == state, (stage, state)
            put(stage="recording", stage_times={"recording": time.time() - 5 * 3600})
            assert await waiting() == ["not_sent"]
            put(stage="done", stage_times={"done": time.time()})
            Path(paths["profile_json_path"]).write_text('{"players": {}}')
            assert await waiting() == ["not_yours"], "ready, but no typed name is the player's"
            db.claim("owner", JOB, "player_1")
            assert await waiting() == []
            put(stage="error", analysis_failed=True, tries=1)

            # nothing that looks like tennis: say what to check, and don't offer to look at the same video again
            m._dispatches().pop(f"analysis:{JOB}", None)
            nothing = SimpleNamespace(remote=lambda *_: {"no_play": True})
            with patch.object(m, "to_pipeline_fps_remote", nothing), patch.object(m, "make_watch_copy_remote", SimpleNamespace(spawn=lambda *_: None)), \
                 patch.object(m, "_run_detection_chunked", lambda *_: None), patch.object(m, "run_cpu_pipeline_remote", nothing):
                m.run_full_job_remote.local(JOB, "ball", "players")
            st = await status()
            assert st["stage"] == "error" and st["message"] == m.NO_PLAY and not st["can_retry"], st
            assert await retry(mine) == 409
            m._queue_analysis(JOB)
            fail()
            assert (await status())["message"] == m.ANALYSIS_FAILED, "a new court marking starts afresh"

            Path(paths["video_path"]).unlink()
            assert not (await status())["can_retry"], "no video left: nothing to try again with"
    print("PASS: failed matches say so in plain words and can be tried again, three times at most")


if __name__ == "__main__":
    import dev_server as local
    with tempfile.TemporaryDirectory(prefix="retry-") as d:
        local.TMP = local.modal_app.JOBS_DIR = d
        asyncio.run(exercise(local))
