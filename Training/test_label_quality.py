"""No private videos, model or GPU required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import auto_label
import label_quality as quality
from video_splits import RESERVED, check_names, training_video


class Quality(unittest.TestCase):
    def test_excluded_sources_and_prefixes(self):
        for name in (*RESERVED, "short", "a*123456789"):
            with self.assertRaises(ValueError):
                training_video(name)
        for name in RESERVED:
            with self.assertRaises(ValueError):
                check_names([f"far_r2_{name}_f000001.jpg"])

    def test_model_support_and_motion(self):
        for fps, k in ((60, 4), (30, 3)):
            r = dict(state="BALL", box=[0, 0, 8, 8], travel=160, model_pts=2*k,
                     support=2*k, score=k)
            self.assertTrue(auto_label.training_sure(r, fps))
            for bad in (dict(travel=159), dict(model_pts=2*k-1), dict(fill_sure=True), dict(box=None)):
                self.assertFalse(auto_label.training_sure({**r, **bad}, fps))

    def test_spot_gate(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(quality, "REVIEWS", Path(tmp) / "reviews"):
            folder = Path(tmp) / "abcdefghijk"
            for group in ("sure", "sure_near"):
                pool = folder / group
                for child in ("labels", "images"):
                    (pool / child).mkdir(parents=True)
                for n in range(51):
                    name = f"{folder.name}_f{n:06d}"
                    (pool / "images" / f"{name}.jpg").write_bytes(b"fixture")
                    (pool / "labels" / f"{name}.txt").write_text("0 0.5 0.5 0.01 0.01")
            self.assertEqual(quality.status(folder, prepare=True)[0], "incomplete")
            review = quality.REVIEWS / folder.name / "review"
            rows = json.loads((review / "review.json").read_text())
            answers = {row["name"]: dict(ok=i >= 2, box=row["box"]) for i, row in enumerate(rows)}
            self.assertEqual(len(answers), 50)
            path = review / "decisions.json"
            path.write_text(json.dumps(answers))
            self.assertEqual(quality.status(folder, prepare=True)[0], "pass")
            dataset = Path(tmp) / "dataset"
            for split in ("train", "valid"):
                images = dataset / split / "images"
                images.mkdir(parents=True)
                (images / f"sure_r0_{rows[3]['name']}.jpg").write_bytes(b"fixture")
            with patch.object(quality, "POOL", folder.parent):
                quality.require_approved(dataset)
                bad = images / f"far_r2_{rows[0]['name']}.jpg"
                bad.write_bytes(b"fixture")
                with self.assertRaisesRegex(ValueError, "rejected frames"):
                    quality.require_approved(dataset)
                bad.unlink()
            answers[rows[2]["name"]]["box"] = [1, 2, 3, 4]
            path.write_text(json.dumps(answers))
            self.assertEqual(quality.status(folder)[0], "fail")
            with patch.object(quality, "POOL", folder.parent), self.assertRaises(ValueError):
                quality.require_approved(dataset)
            answers[rows[3]["name"]]["skip"] = True
            path.write_text(json.dumps(answers))
            self.assertEqual(quality.status(folder)[0], "incomplete")
            (pool / "labels" / f"{name}.txt").unlink()
            (pool / "images" / f"{name}.jpg").unlink()
            self.assertEqual(quality.status(folder)[0], "stale")


if __name__ == "__main__":
    unittest.main()
