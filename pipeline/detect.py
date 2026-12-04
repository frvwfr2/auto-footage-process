"""Fast detection pass for long recordings (no tracking, no calibration needed).

Run on a low-frame-rate stitched video (stitch.py --fps 4 --no-audio). Writes <video>_dets.csv with one row
per person detection: frame, time_s, x1, y1, x2, y2, conf, yaw_l, yaw_r, pitch_top, pitch_bot.
Angles are degrees in the stitched panorama's frame (from <video>.geom.json), used to aim the virtual
camera. Field positions are added later from a calibration (see add_field_coords), so this slow pass can
run before anyone has clicked the field corners.
"""
import argparse
import csv

import cv2
import numpy as np
from ultralytics import YOLO

from geometry import FieldMap, Geometry

PERSON = 0


def add_field_coords(dets, calib_path):
    """field_x/field_y (metres) from the foot point of each box."""
    fm = FieldMap.load(calib_path)
    fx, fy = fm.pixel_to_field(((dets.x1 + dets.x2) / 2).values, dets.y2.values)
    return dets.assign(field_x=np.round(fx, 2), field_y=np.round(fy, 2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video")
    p.add_argument("--geom", default=None, help="default <video>.geom.json")
    p.add_argument("--out", default=None)
    p.add_argument("--model", default="yolo11m.pt")
    p.add_argument("--imgsz", type=int, default=None, help="default native width")
    p.add_argument("--conf", type=float, default=0.25)
    a = p.parse_args()

    stem = a.video.rsplit(".", 1)[0]
    geo = Geometry.load(a.geom or stem + ".geom.json")
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    imgsz = a.imgsz or int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 32 * 32
    cap.release()

    out = a.out or stem + "_dets.csv"
    model = YOLO(a.model)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "x1", "y1", "x2", "y2", "conf", "yaw_l", "yaw_r", "pitch_top", "pitch_bot"])
        for i, r in enumerate(model.predict(a.video, stream=True, classes=[PERSON], imgsz=imgsz,
                                            conf=a.conf, half=True, verbose=False)):
            b = r.boxes.xyxy.cpu().numpy()
            if len(b):
                c = r.boxes.conf.cpu().numpy()
                yl, pt = geo.pixel_to_angles(b[:, 0], b[:, 1])
                yr, pb = geo.pixel_to_angles(b[:, 2], b[:, 3])
                t = round(i / fps, 3)
                for j in range(len(b)):
                    w.writerow([i, t, *np.round(b[j], 1), round(float(c[j]), 3),
                                *(round(float(np.degrees(v[j])), 3) for v in (yl, yr, pt, pb))])
            if i % 1000 == 0:
                print(f"frame {i}/{n_frames}", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
