"""Detect and track players in a stitched field video.

Writes an annotated video and a CSV of per-frame tracks:
frame, time_s, track_id, x1, y1, x2, y2, foot_x, foot_y, conf[, field_x, field_y]
(foot_x/foot_y = bottom-centre of the box in pixels; field_x/field_y = metres, with --calib.)

With --calib, detections whose feet fall outside the field (plus --margin) are dropped
before tracking, so spectators, sidelines and neighbouring games never get track ids.
"""
import argparse
import csv
import os

import cv2
import numpy as np
from ultralytics import YOLO

from calibrate import draw_field
from geometry import FieldMap

PERSON = 0


def field_filter(fm, margin):
    def on_predict_postprocess_end(predictor):
        for i, r in enumerate(predictor.results):
            xyxy = r.boxes.xyxy.cpu().numpy()
            if not len(xyxy):
                continue
            fx, fy = fm.pixel_to_field((xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3])
            keep = np.flatnonzero(fm.in_field(fx, fy, margin))
            feats = getattr(r, "feats", None)  # ReID features; Results indexing doesn't carry them
            predictor.results[i] = r[keep]
            if feats is not None and len(feats):
                predictor.results[i].feats = feats[keep]
    return on_predict_postprocess_end


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("--out-video", default=None)
    p.add_argument("--out-csv", default=None)
    p.add_argument("--model", default="yolo11m.pt")
    p.add_argument("--tracker", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "field_botsort_reid.yaml"),
                   help="tracker config: field_botsort_reid.yaml (default), field_botsort.yaml (no ReID), "
                        "or ultralytics' botsort.yaml / bytetrack.yaml")
    p.add_argument("--imgsz", type=int, default=None, help="inference size; default native width, so distant players stay detectable")
    p.add_argument("--conf", type=float, default=0.2)
    p.add_argument("--calib", default=None, help="field calibration; default <input>.calib.json if it exists")
    p.add_argument("--no-calib", action="store_true", help="ignore any calibration file")
    p.add_argument("--margin", type=float, default=2.0, help="metres outside the field still counted as in")
    p.add_argument("--max-frames", type=int, default=None)
    a = p.parse_args()

    stem = a.input.rsplit(".", 1)[0]
    out_video = a.out_video or f"{stem}_tracked.mp4"
    out_csv = a.out_csv or f"{stem}_tracks.csv"
    calib = a.calib or (stem + ".calib.json" if os.path.exists(stem + ".calib.json") else None)
    fm = FieldMap.load(calib) if calib and not a.no_calib else None
    if fm:
        print(f"using calibration {calib}")

    cap = cv2.VideoCapture(a.input)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    imgsz = a.imgsz or int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 32 * 32
    cap.release()

    model = YOLO(a.model)
    if fm:
        # Registered before model.track() adds its tracker callback, so this runs first.
        model.add_callback("on_predict_postprocess_end", field_filter(fm, a.margin))
    writer = None
    ids_seen = set()
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "track_id", "x1", "y1", "x2", "y2", "foot_x", "foot_y", "conf"]
                   + (["field_x", "field_y"] if fm else []))
        results = model.track(
            a.input, stream=True, persist=True, tracker=a.tracker,
            classes=[PERSON], imgsz=imgsz, conf=a.conf, verbose=False,
        )
        for i, r in enumerate(results):
            if a.max_frames and i >= a.max_frames:
                break
            boxes = r.boxes
            if boxes.id is not None:
                xyxy = boxes.xyxy.cpu().numpy()
                foot_u, foot_v = (xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]
                if fm:
                    fx, fy = fm.pixel_to_field(foot_u, foot_v)
                for j, (tid, c) in enumerate(zip(boxes.id.int().tolist(), boxes.conf.tolist())):
                    ids_seen.add(tid)
                    row = [i, round(i / fps, 3), tid, *(round(float(v), 1) for v in xyxy[j]),
                           round(float(foot_u[j]), 1), round(float(foot_v[j]), 1), round(c, 3)]
                    if fm:
                        row += [round(float(fx[j]), 2), round(float(fy[j]), 2)]
                    w.writerow(row)
            frame = r.plot(line_width=1, font_size=8)
            if fm:
                draw_field(frame, fm)
            if writer is None:
                h, wd = frame.shape[:2]
                writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (wd, h))
            writer.write(frame)
            if i % 100 == 0:
                print(f"frame {i}: {len(boxes)} people, {len(ids_seen)} unique ids so far")
    if writer:
        writer.release()
    print(f"done: {out_video}, {out_csv}, {len(ids_seen)} unique track ids")


if __name__ == "__main__":
    main()
