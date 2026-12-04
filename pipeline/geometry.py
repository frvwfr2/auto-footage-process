"""Pixel <-> ground-plane geometry for stitched equirectangular crops.

Each pixel of an equirectangular image is a viewing direction (yaw, pitch). Assuming a
level camera at height 1 above flat ground, a pixel below the horizon hits the ground at
    r = 1 / tan(-pitch),  (gx, gy) = (r sin yaw, r cos yaw)
The "ground" coordinates are therefore in units of camera height. A homography fitted
from ground coords to field landmarks absorbs the unknown height and small camera tilts.
"""
import json

import cv2
import numpy as np


class Geometry:
    def __init__(self, geom):
        self.W = geom["equi_width"]
        self.H = geom["equi_height"]
        self.cx = geom["crop_x"]
        self.cy = geom["crop_y"]
        self.cw = geom["crop_w"]
        self.ch = geom["crop_h"]

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f))

    def pixel_to_angles(self, u, v):
        u = np.asarray(u, float) + self.cx
        v = np.asarray(v, float) + self.cy
        yaw = (u / self.W) * 2 * np.pi - np.pi
        pitch = np.pi / 2 - (v / self.H) * np.pi
        return yaw, pitch

    def angles_to_pixel(self, yaw, pitch):
        u = (np.asarray(yaw) + np.pi) / (2 * np.pi) * self.W - self.cx
        v = (np.pi / 2 - np.asarray(pitch)) / np.pi * self.H - self.cy
        return u, v

    def pixel_to_ground(self, u, v):
        """Ground coords (camera-height units). Points at/above the horizon -> nan."""
        yaw, pitch = self.pixel_to_angles(u, v)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(pitch < -1e-3, 1.0 / np.tan(-pitch), np.nan)
        return r * np.sin(yaw), r * np.cos(yaw)

    def ground_to_pixel(self, gx, gy):
        gx, gy = np.asarray(gx, float), np.asarray(gy, float)
        yaw = np.arctan2(gx, gy)
        pitch = -np.arctan2(1.0, np.hypot(gx, gy))
        return self.angles_to_pixel(yaw, pitch)


class FieldMap:
    """Pixel <-> field metres, from a stitch geometry plus a fitted ground->field homography."""

    def __init__(self, geometry, H, length, width):
        self.geo = geometry
        self.H = np.asarray(H, float)
        self.Hinv = np.linalg.inv(self.H)
        self.length = length
        self.width = width

    @classmethod
    def load(cls, calib_path):
        with open(calib_path) as f:
            c = json.load(f)
        return cls(Geometry(c["geometry"]), c["homography"], c["field"]["length"], c["field"]["width"])

    def pixel_to_field(self, u, v):
        gx, gy = self.geo.pixel_to_ground(u, v)
        pts = np.stack([np.atleast_1d(gx), np.atleast_1d(gy)], -1).reshape(-1, 1, 2)
        out = cv2.perspectiveTransform(pts.astype(np.float64), self.H).reshape(-1, 2)
        return out[:, 0], out[:, 1]

    def field_to_pixel(self, fx, fy):
        pts = np.stack([np.atleast_1d(fx), np.atleast_1d(fy)], -1).reshape(-1, 1, 2)
        g = cv2.perspectiveTransform(pts.astype(np.float64), self.Hinv).reshape(-1, 2)
        return self.geo.ground_to_pixel(g[:, 0], g[:, 1])

    def in_field(self, fx, fy, margin=0.0):
        fx, fy = np.asarray(fx), np.asarray(fy)
        return ((fx >= -margin) & (fx <= self.length + margin)
                & (fy >= -margin) & (fy <= self.width + margin))
