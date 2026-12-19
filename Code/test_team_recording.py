"""Signed-in team rehearsal in one isolated local ASGI app.

Real court marking, concurrent chunk uploads, retry, assembly, profile generation,
history and coach dashboard. A four-second generated video and synthetic events
replace cloud inference. This is not a measurement of cloud latency or accuracy.
Run from the repository root with python Code/test_team_recording.py.
"""
import argparse
import asyncio
import collections
import json
import tempfile
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pandas as pd

from load_test import POINTS
from test_recording_assembly import make_recording
from test_rally_outcomes import ev
import player_profile


async def exercise(count, local):
    root = Path(local.TMP)
    m = local.modal_app
    db = local.accounts.Accounts(local._store)
    local.accounts.PW_ROUNDS = 1000
    coach, team = db.create_team("Practice", "coach", "offline1", "Coach")
    coach_headers = {"x-session": db.new_session(coach["username"])}
    for i in range(count):
        db.join_team(team["code"], f"player{i}", "offline1", f"Player {i}")
    db.join_team(team["code"], "returner", "offline1", "Returner")
    import cv2
    import numpy as np
    # Calibration is manual. A blank court-sized image needs no private footage.
    frame = cv2.imencode(".jpg", np.zeros((2160, 3840, 3), dtype=np.uint8))[1].tobytes()
    src = root / "fixture.mp4"
    make_recording(str(src), "mp4")
    data = src.read_bytes()
    chunk = (len(data)+3)//4
    parts = [data[i:i+chunk] for i in range(0, len(data), chunk)]
    calls = collections.Counter()
    pending = []

    def schedule(job, *args):
        calls["assembly", job] += 1
        pending.append((job, *args))

    def replay(job, *_):
        calls["analysis", job] += 1
        paths = m._job_paths(job)
        names = m._read_json(paths["names_json_path"])
        events = pd.DataFrame([ev(1, 2, "hit", "near", 100, 200),
                               ev(1, 24, "bounce", None, 1608, 595, True),
                               ev(1, 52, "hit", "far", 2300, 250),
                               ev(1, 68, "net", None, 1188)])
        events["shot_type"] = ["serve", None, "groundstroke", None]
        profile = player_profile.build_profiles(events, names=names, fps=30)
        profile["match"].update(m._read_json(f"{paths['job_dir']}/recording.json"))
        Path(paths["profile_json_path"]).write_text(json.dumps(profile))
        m._write_status(job, stage="done", profile=profile)

    def unpack(args):
        m.finish_recording_remote.local(*args)

    async def record(client, i):
        headers = {"x-session": db.new_session(f"player{i}")}
        async def post(url, **kwargs):
            response = await client.post(url, headers=headers, **kwargs)
            response.raise_for_status()
            return response.json()
        job = (await post("/api/record/init", data={"mime": "video/mp4"}))["job_id"]
        await post(f"/api/record/{job}/frame", files={"file": ("frame.jpg", frame, "image/jpeg")})
        mark = await post("/api/calibrate", data={"job_id": job, "points_json": json.dumps(POINTS),
                          "player1_name": f"Player {i}", "player2_name": "Returner"})
        assert mark["status"] == "recording"
        async def send(index):
            response = await client.put(f"/api/upload/{job}/part/{index}", headers=headers, content=parts[index])
            response.raise_for_status()
        # A duplicate write overlaps, then the client resumes the missing first chunk.
        await asyncio.gather(*(send(k) for k in [3, 2, 1, 1]))
        saved = await client.get(f"/api/upload/{job}/parts", headers=headers)
        assert saved.json()["parts"] == [1, 2, 3], saved.text
        await send(0)
        finish = {"pieces": len(parts), "size": len(data), "segments": "[0]"}
        await asyncio.gather(*(post(f"/api/record/{job}/finish", data=finish) for _ in range(2)))
        return job, headers, finish

    # Never enqueue anything on Modal. Only local storage and CPU stages are exercised.
    with patch.object(m, "finish_recording_remote", SimpleNamespace(
            spawn=schedule, local=m.finish_recording_remote.local)), \
         patch.object(m, "run_full_job_remote", SimpleNamespace(spawn=replay)):
        app = m.web_app.get_raw_f()()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://local.test") as client:
            start = time.perf_counter()
            jobs = await asyncio.gather(*(record(client, i) for i in range(count)))
            assert len(pending) == count
            # Bound simultaneous ffmpeg processes on the laptop.
            slots = asyncio.Semaphore(3)
            async def assemble(args):
                async with slots:
                    await asyncio.to_thread(unpack, args)
            await asyncio.gather(*(assemble(args) for args in pending))
            for i, (job, headers, finish) in enumerate(jobs):
                retry = await client.post(f"/api/record/{job}/finish", data=finish, headers=headers)
                retry.raise_for_status()
                assert calls["assembly", job] == calls["analysis", job] == 1
                profile = (await client.get(f"/api/profile/{job}", headers=headers)).json()
                assert profile["players"]["player_1"]["name"] == f"Player {i}"
                assert not profile["match"]["partial"]
                history = (await client.get("/api/progress", headers=headers)).json()["matches"]
                assert [x["job_id"] for x in history] == [job]
            players = (await client.get("/api/team", headers=coach_headers)).json()["players"]
            assert next(p for p in players if p["username"] == "returner")["matches"] == count
            print(f"PASS: {count} signed-in players, {count} local reports, all retries deduplicated, "
                  f"one shared opponent with {count} matches, {time.perf_counter()-start:.1f}s (synthetic events)")


if __name__ == "__main__":
    import dev_server as local
    parser = argparse.ArgumentParser()
    parser.add_argument("--players", type=int, default=3)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="team-rehearsal-") as d:
        local.TMP = local.modal_app.JOBS_DIR = d
        asyncio.run(exercise(args.players, local))
