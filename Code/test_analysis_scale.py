"""Native coordinate regression tests without footage or weights."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

import analysis
import test_gap_estimation
import transform


class GeometryTests(unittest.TestCase):
    def test_wide_rebound_needs_actual_continuous_flight(self):
        # The two descents are more than four frames apart, so a fixed
        # four-frame velocity fit misses this contact.
        def detect(**changes):
            data = dict(frame=[110, 115, 116, 117, 118],
                        pixel_x=[100, 200, 220, 230, 236], pixel_y=[630, 730, 760, 728, 698],
                        x1=0, x2=12, y1=0, y2=12, table_x=1150, table_y=-185, confidence=.8)
            data.update(changes)
            samples = analysis._real_ball_detections(pd.DataFrame(data)).set_index("frame", drop=False)
            return analysis._wide_rebound(samples, 100, 145)
        self.assertEqual(detect()["frame"], 116)
        self.assertFalse(detect()["in_bounds"])
        self.assertIsNone(detect(table_y=50))
        self.assertIsNone(detect(table_y=-2))
        self.assertIsNone(detect(confidence=[.8, .8, np.nan, .8, .8]))
        self.assertIsNone(detect(frame=[104, 115, 116, 117, 118]))
        self.assertIsNone(detect(pixel_x=[100, 200, 220, 178, 145]))
        self.assertIsNone(detect(pixel_y=[630, 730, 760, 753, 766]))
        self.assertIsNone(detect(pixel_x=[100, 200, 890, 900, 906]))
        self.assertIsNone(detect(pixel_y=[630, 654, 656, 652, 650]))

    def test_net_stall_requires_sustained_observations(self):
        # Same approach and apparent stop, three ways to sample the flight.
        def stall(post):
            frames = np.r_[0:6, post]
            x = np.zeros(len(frames))
            y = 500 + 20 * np.minimum(frames, 6)
            proj = np.full(len(frames), analysis.config.NET_POSITION_OFFSET)
            return analysis._net_stall_at(frames, x, y, proj, 6)
        self.assertFalse(stall([6, 7, 8, 9, 10, 12]))
        self.assertFalse(stall([6, 7, 8, 17, 18, 19, 20, 21]))
        self.assertTrue(stall([6, 8, 10, 12, 14, 16, 18, 20]))

    def test_net_stall_distinguishes_far_court_rebound(self):
        frames = np.arange(20)
        x = np.zeros(20)
        y = np.array([480, 500, 520, 540, 560, 580, 600, 620, 640, 620,
                      600, 580, 570, 560, 555, 550, 550, 550, 550, 550])
        def stall(depth, pixels=y):
            projection = np.full(len(frames), analysis.config.NET_POSITION_OFFSET + depth)
            return analysis._net_stall_at(frames, x, pixels, projection, 4)
        self.assertTrue(stall(20))  # ball drops and bounces beside the net
        self.assertFalse(stall(250))  # sustained rebound well across the net
        self.assertTrue(stall(250, np.minimum(y, 570)))  # no substantial rebound

    def test_projection_equivalence(self):
        rng = np.random.default_rng(42)
        points = np.vstack([rng.uniform(-200, 1500, (1500, 2)), [np.nan, 30], [25, np.nan],
                            [-80, -25], [1080, 525], [1081, 525], [1080, 526]])
        for matrix in (np.eye(3), np.array([[1.7, 0, 33], [0.2, 0.61, 0], [0, 0.001, 1]])):
            params = (matrix, 1000, 500, 80, 25)
            clipped, raw = transform._project_positions(*points.T, *params)
            expected = np.array([transform._to_table_coords(x, y, *params) for x, y in points], float)
            np.testing.assert_array_equal(clipped, expected)
            np.testing.assert_array_equal(raw, [transform._project_unclipped(x, y, matrix) for x, y in points])
        for xy in ([], [np.nan]):
            for projected in transform._project_positions(xy, xy, np.eye(3), 100, 60, 10):
                self.assertEqual(projected.shape, (len(xy), 2))
                self.assertTrue(np.isnan(projected).all())

    def test_missing_players_and_short_gap(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            np.save(root / "matrix.npy", np.eye(3))
            rows = pd.DataFrame({"type": "ball", "track_id": 1, "confidence": 0.9,
                                 "pixel_x": [5, None, 25], "pixel_y": [10, None, 30],
                                 "frame": [0, 1, 2], "x1": None, "x2": None, "y2": None})
            rows.to_csv(root / "raw.csv", index=False)
            out = transform.interpolate_and_transform(root / "raw.csv", root / "matrix.npy", root / "match.csv")
            self.assertEqual(out.table_x.tolist(), [5, 15, 25])
            self.assertEqual(out.table_y.tolist(), [10, 20, 30])

    def test_reference_units(self):
        native = pd.DataFrame([dict(frame=4, pixel_x=120, pixel_y=60, x1=110, x2=130, y1=55, y2=65,
                                    table_x=1100, table_y=450, proj_x=2600, confidence=0.8)])
        scaled = analysis._reference_pixels(native, 1080)
        for k in native:
            self.assertEqual(scaled[k][0], native[k][0] * (2 if k in
                             ("pixel_x", "pixel_y", "x1", "x2", "y1", "y2") else 1))
        self.assertEqual(native.x1[0], 110)
        with self.assertRaises(ValueError):
            analysis._reference_pixels(native, 0)

    def test_full_gap_fixture_at_two_sizes(self):
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            try:
                os.chdir(tmp)
                test_gap_estimation.test_full_run_analysis_with_gap()
                geometry = pd.read_csv("test_gap_match_data.csv")
                for k in ("pixel_x", "pixel_y", "x1", "x2", "y1", "y2"):
                    geometry[k] *= 0.5
                geometry.to_csv("half.csv", index=False)
                analysis.run_analysis("half.csv", output_path="half_events.csv", frame_height=1080)
                pd.testing.assert_frame_equal(pd.read_csv("test_gap_rally_events.csv"),
                                              pd.read_csv("half_events.csv"))
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
