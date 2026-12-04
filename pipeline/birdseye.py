"""Render a top-down view of the ground plane from one frame of a stitched clip.

Camera at the centre-bottom; units are camera heights. Useful for checking field lines
and calibration (with --calib, the fitted field rectangle is drawn in red).
"""
import argparse

import cv2
import numpy as np

from geometry import FieldMap, Geometry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video")
    p.add_argument("output")
    p.add_argument("--time", type=float, default=0)
    p.add_argument("--geom", default=None, help="default: <video>.geom.json")
    p.add_argument("--calib", default=None)
    p.add_argument("--extent", type=float, default=40, help="half-width of the view, camera heights")
    p.add_argument("--ppu", type=float, default=20, help="output pixels per camera height")
    a = p.parse_args()

    geo = Geometry.load(a.geom or a.video.rsplit(".", 1)[0] + ".geom.json")
    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_MSEC, a.time * 1000)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("could not read frame")

    n = int(2 * a.extent * a.ppu)
    xs = np.linspace(-a.extent, a.extent, n)
    ys = np.linspace(2 * a.extent, 0, n)  # forward is up
    gx, gy = np.meshgrid(xs, ys)
    u, v = geo.ground_to_pixel(gx, gy)
    top = cv2.remap(frame, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def to_img(x, y):
        return np.stack([(x + a.extent) * a.ppu, (2 * a.extent - y) * a.ppu], -1).astype(np.int32)

    for r in range(10, int(2 * a.extent) + 1, 10):  # range rings every 10 camera heights
        cv2.circle(top, tuple(to_img(0, 0)), int(r * a.ppu), (255, 255, 255), 1)
    if a.calib:
        fm = FieldMap.load(a.calib)
        L, Wd = fm.length, fm.width
        edge = np.linspace(0, 1, 50)
        fx = np.concatenate([edge * L, np.full(50, L), (1 - edge) * L, np.zeros(50)])
        fy = np.concatenate([np.zeros(50), edge * Wd, np.full(50, Wd), (1 - edge) * Wd])
        pts = np.stack([fx, fy], -1).reshape(-1, 1, 2)
        g = cv2.perspectiveTransform(pts, fm.Hinv).reshape(-1, 2)
        cv2.polylines(top, [to_img(g[:, 0], g[:, 1])], True, (0, 0, 255), 2)
    cv2.imwrite(a.output, top)


if __name__ == "__main__":
    main()
