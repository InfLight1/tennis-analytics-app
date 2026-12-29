"""A phone hung up after pressing record: the court can be marked on a later picture, and everything is measured from that moment.

The real web app, locally; nothing is sent to Modal. Run from the repository root: python Code/test_marking_moment.py
"""
import asyncio
import json
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import httpx
import numpy as np

JOB = "abcdef123457"
CORNERS = {"baseline_near_left": (100, 330), "baseline_near_right": (540, 330), "baseline_far_right": (400, 120),
           "baseline_far_left": (240, 120)}


async def exercise(local):
    m, started = local.modal_app, []
    db = local.accounts.Accounts(local._store)
    local.accounts.PW_ROUNDS = 1000
    _, team = db.create_team("Practice", "coach", "offline1", "Coach")
    for name in ("owner", "other"):
        db.join_team(team["code"], name, "offline1", name.title())
    db.set_owner(JOB, "owner")
    mine, theirs = ({"x-session": db.new_session(n)} for n in ("owner", "other"))
    path = m._job_paths(JOB)
    Path(path["video_path"]).parent.mkdir(parents=True)
    # two seconds of nothing, then a bright picture
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=640x360:r=30:d=2", "-f", "lavfi", "-i",
                    "color=white:s=640x360:r=30:d=2", "-filter_complex", "[0][1]concat=n=2:v=1", path["video_path"]], check=True)

    transport = httpx.ASGITransport(app=m.web_app.get_raw_f()())
    async with httpx.AsyncClient(transport=transport, base_url="http://local.test") as client:
        async def brightness(**params):
            r = await client.get(f"/api/frame/{JOB}", headers=mine, params=params)
            assert r.status_code == 200, r.text
            return cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR).mean()

        assert await brightness() < 20, "the first picture, as long as nobody asks for another"
        assert (await client.get(f"/api/frame/{JOB}", headers=mine, params={"at": 60})).status_code == 404, "past the end"
        assert (await client.get(f"/api/frame/{JOB}", headers=theirs, params={"at": 3})).status_code == 403
        assert await brightness(at=3) > 200
        assert await brightness() > 200, "from now on this is the marking picture"

        court = np.float32([(0, 0), (0, 823), (2377, 823), (2377, 0)])
        to_picture = cv2.getPerspectiveTransform(court, np.float32(list(CORNERS.values())))
        service = cv2.perspectiveTransform(np.float32([[(549, 0)], [(549, 823)], [(1188.5, 411.5)]]), to_picture)[:, 0]
        points = {**CORNERS, **dict(zip(("service_line_near_left", "service_line_near_right", "net_center"), service.tolist()))}
        with patch.object(m, "run_full_job_remote", SimpleNamespace(spawn=lambda job, *_: started.append(job))):
            r = await client.post("/api/calibrate", headers=mine, data={"job_id": JOB, "points_json": json.dumps(points)})
        assert r.status_code == 200 and started == [JOB], r.text
        assert m._marked_moment(path) == 3
    print("PASS: the court can be marked on a later picture")


if __name__ == "__main__":
    import dev_server as local
    with tempfile.TemporaryDirectory(prefix="moment-") as d:
        local.TMP = local.modal_app.JOBS_DIR = d
        asyncio.run(exercise(local))
