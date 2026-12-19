"""Experimental, offline check for a camera that moved after court marking.

Inputs are a reference frame, its pixel-to-court transform, and a later
frame from the same fixed camera. Only correct small, well-supported shifts.
Callers must inspect the status before using a correction. Unverified
frames keep their original calibration and must not count as confirmed.
"""
from dataclasses import dataclass

import cv2
import numpy as np

import config


@dataclass
class Registration:
    status: str
    matrix: np.ndarray
    inliers: int = 0
    shift_px: float = 0.0


def _warp(points, matrix):
    return cv2.perspectiveTransform(np.asarray(points, np.float32).reshape(1, -1, 2), matrix)[0]


class CourtMotion:
    def __init__(self, reference, matrix):
        self.shape = reference.shape[:2]
        self.matrix = np.asarray(matrix, dtype=np.float64)
        w, h = config.TABLE_W, config.TABLE_H
        self.court = _warp([[0, 0], [0, h], [w, h], [w, 0], [w/2, h/2]], np.linalg.inv(self.matrix))
        self.detector = cv2.SIFT_create(nfeatures=2500)
        self.keys, self.descriptors = self._features(reference)

    def _features(self, frame):
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame.copy()
        # Keep score graphics and sky above the far end out of the fit.
        grey[:round(self.shape[0] * 0.23)] = 0
        return self.detector.detectAndCompute(grey, None)

    def compare(self, frame):
        if frame.shape[:2] != self.shape:
            return Registration("size_changed", self.matrix)
        keys, descriptors = self._features(frame)
        if self.descriptors is None or descriptors is None or len(descriptors) < 2:
            return Registration("unverified", self.matrix)
        pairs = cv2.BFMatcher().knnMatch(self.descriptors, descriptors, k=2)
        matches = [a for a, b in pairs if a.distance < 0.72 * b.distance]
        a = np.float32([self.keys[m.queryIdx].pt for m in matches])
        b = np.float32([keys[m.trainIdx].pt for m in matches])
        return self.fit(a, b)

    def fit(self, a, b):
        """Fit reference pixels to current pixels, then invert for court coordinates."""
        if len(a) < 30:
            return Registration("unverified", self.matrix)
        h, w = self.shape
        transform, mask = cv2.findHomography(a, b, cv2.RANSAC, max(1.5, w/640))
        if transform is None or not np.isfinite(transform).all():
            return Registration("unverified", self.matrix)
        n = int(mask.sum())
        supported = a[mask.ravel().astype(bool)]
        if (n < max(30, len(a)*0.5) or np.ptp(supported[:, 0]) < w*0.4
                or np.ptp(supported[:, 1]) < h*0.15):
            return Registration("unverified", self.matrix, n)
        moved = _warp(self.court, transform)
        delta = moved - self.court
        shift = float(np.max(np.linalg.norm(delta, axis=1)))
        # A cut, zoom, or implausible warp requires a fresh manual mark.
        if (not np.isfinite(moved).all() or shift > w*0.1
                or np.max(np.linalg.norm(delta - np.median(delta, axis=0), axis=1)) > w*0.025
                or np.linalg.cond(transform) > 1e6):
            return Registration("remark", self.matrix, n, shift)
        if shift < w*0.002:
            return Registration("stable", self.matrix, n, shift)
        return Registration("adjusted", self.matrix @ np.linalg.inv(transform), n, shift)
