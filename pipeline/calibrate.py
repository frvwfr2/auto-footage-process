"""Calibrate a stitched clip to field coordinates (metres).

Interactive: opens a frame and asks you to click field landmarks in order
(s = skip a landmark you can't see, u = undo, Enter = finish, Esc = abort).
Any 4+ landmarks work, but spread them out — the far corners matter most.
Orange cone candidates are circled in magenta and clicks snap to them; a magnifier
in the top-right follows the cursor.

Field coordinates: x along the sideline from the LEFT back line (as seen from the camera),
y across the field from the NEAR sideline (the one closest to the camera).

Non-interactive: --points file.json with [{"pixel": [u, v], "field": [x, y]}, ...].
"""
import argparse
import json

import cv2
import numpy as np

from geometry import FieldMap, Geometry

FIELDS = {  # length, width, endzone depth (metres)
    "usau": (100.584, 36.576, 18.288),  # 110 x 40 yd, 20 yd endzones
    "wfdf": (100.0, 37.0, 18.0),
}


def landmarks(length, width, ez):
    return [
        ("near sideline / LEFT back corner", (0, 0)),
        ("near sideline / LEFT goal line", (ez, 0)),
        ("near sideline / RIGHT goal line", (length - ez, 0)),
        ("near sideline / RIGHT back corner", (length, 0)),
        ("far sideline / RIGHT back corner", (length, width)),
        ("far sideline / RIGHT goal line", (length - ez, width)),
        ("far sideline / LEFT goal line", (ez, width)),
        ("far sideline / LEFT back corner", (0, width)),
    ]


def fit_homography(geo, pixels, fields):
    gx, gy = geo.pixel_to_ground(*np.array(pixels, float).T)
    ground = np.stack([gx, gy], -1)
    if np.isnan(ground).any():
        raise SystemExit("a clicked point is at/above the horizon")
    H, _ = cv2.findHomography(ground, np.array(fields, float), 0)
    return H


def field_outline(fm, n=60):
    L, W = fm.length, fm.width
    t = np.linspace(0, 1, n)
    fx = np.concatenate([t * L, np.full(n, L), (1 - t) * L, np.zeros(n)])
    fy = np.concatenate([np.zeros(n), t * W, np.full(n, W), (1 - t) * W])
    u, v = fm.field_to_pixel(fx, fy)
    return np.stack([u, v], -1).astype(np.int32)


def draw_field(img, fm, ez=None, color=(0, 0, 255)):
    cv2.polylines(img, [field_outline(fm)], True, color, 2)
    if ez:
        for x in (ez, fm.length - ez):
            u, v = fm.field_to_pixel(np.full(30, x), np.linspace(0, fm.width, 30))
            cv2.polylines(img, [np.stack([u, v], -1).astype(np.int32)], False, color, 1)
    return img


def background_frame(video, times):
    """Median of several frames: removes moving players so cones/lines are unobstructed."""
    cap = cv2.VideoCapture(video)
    frames = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if ok:
            frames.append(f)
    if not frames:
        raise SystemExit("could not read frames")
    return np.median(np.stack(frames), 0).astype(np.uint8)


def find_cones(frame, max_area=60):
    """Centres of small orange blobs (field-corner cones)."""
    mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), (0, 130, 150), (22, 255, 255))
    n, _, stats, cent = cv2.connectedComponentsWithStats(mask)
    return [tuple(cent[i]) for i in range(1, n) if 2 <= stats[i, cv2.CC_STAT_AREA] <= max_area]


def click_points(frame, marks, cones=(), max_w=1800, zoom=4, mag=240, snap_px=12):
    scale = min(1.0, max_w / frame.shape[1])
    pts = []
    mouse = [0, 0]

    def redraw():
        img = frame.copy()
        for c in cones:
            cv2.circle(img, (int(c[0]), int(c[1])), 10, (255, 0, 255), 1)
        for (name, _), p in zip(marks, pts):
            if p is not None:
                cv2.circle(img, (int(p[0]), int(p[1])), 6, (0, 0, 255), 2)
        disp = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        # magnifier around the cursor, drawn in the top-right corner
        fx, fy = int(mouse[0] / scale), int(mouse[1] / scale)
        r = mag // (2 * zoom)
        padded = cv2.copyMakeBorder(img, r, r, r, r, cv2.BORDER_CONSTANT)
        patch = cv2.resize(padded[fy:fy + 2 * r, fx:fx + 2 * r], (mag, mag), interpolation=cv2.INTER_NEAREST)
        cv2.drawMarker(patch, (mag // 2, mag // 2), (0, 255, 255), cv2.MARKER_CROSS, 20, 1)
        x0 = disp.shape[1] - mag - 10
        disp[50:50 + mag, x0:x0 + mag] = patch
        cv2.rectangle(disp, (x0, 50), (x0 + mag, 50 + mag), (255, 255, 255), 1)
        msg = f"click: {marks[len(pts)][0]}   (s=skip u=undo Enter=done)" if len(pts) < len(marks) else "Enter=done u=undo"
        cv2.putText(disp, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(disp, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow("calibrate", disp)

    def on_mouse(event, x, y, *_):
        mouse[:] = [x, y]
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < len(marks):
            p = (x / scale, y / scale)
            near = [c for c in cones if np.hypot(c[0] - p[0], c[1] - p[1]) < snap_px / scale]
            if near:  # snap to the closest detected cone centre
                p = min(near, key=lambda c: np.hypot(c[0] - p[0], c[1] - p[1]))
            pts.append(p)
        redraw()

    cv2.namedWindow("calibrate", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("calibrate", on_mouse)
    redraw()
    while True:
        k = cv2.waitKey(50) & 0xFF
        if k == 27:
            raise SystemExit("aborted")
        if k == ord("s") and len(pts) < len(marks):
            pts.append(None)
        elif k == ord("u") and pts:
            pts.pop()
        elif k in (13, 10):
            break
        else:
            continue
        redraw()
    cv2.destroyAllWindows()
    return [(p, f) for p, (_, f) in zip(pts, marks) if p is not None]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--time", type=float, default=0, help="start of the frames to calibrate on (s)")
    p.add_argument("--frames", type=int, default=10, help="frames (3 s apart) median-combined to remove moving players")
    p.add_argument("--field", choices=FIELDS, default="usau")
    p.add_argument("--geom", default=None, help="default: <video>.geom.json")
    p.add_argument("--points", default=None, help="JSON landmark list instead of clicking")
    p.add_argument("--out", default=None, help="default: <video>.calib.json")
    a = p.parse_args()

    stem = a.video.rsplit(".", 1)[0]
    geo_path = a.geom or stem + ".geom.json"
    with open(geo_path) as f:
        geom = json.load(f)
    geo = Geometry(geom)
    length, width, ez = FIELDS[a.field]

    frame = background_frame(a.video, [a.time + 3 * k for k in range(a.frames)])

    if a.points:
        with open(a.points) as f:
            pairs = [(tuple(d["pixel"]), tuple(d["field"])) for d in json.load(f)]
    else:
        cones = find_cones(frame)
        print(f"{len(cones)} orange cone candidates circled in magenta; clicks near one snap to it")
        pairs = click_points(frame, landmarks(length, width, ez), cones)
    if len(pairs) < 4:
        raise SystemExit("need at least 4 landmarks")

    H = fit_homography(geo, [p for p, _ in pairs], [f for _, f in pairs])
    calib = {
        "geometry": geom,
        "homography": H.tolist(),
        "field": {"type": a.field, "length": length, "width": width, "endzone": ez},
        "points": [{"pixel": list(p), "field": list(f)} for p, f in pairs],
    }
    fm = FieldMap(geo, H, length, width)
    fx, fy = fm.pixel_to_field(*np.array([p for p, _ in pairs]).T)
    err = np.hypot(fx - [f[0] for _, f in pairs], fy - [f[1] for _, f in pairs])
    print("reprojection error (m):", np.round(err, 2).tolist())

    out = a.out or stem + ".calib.json"
    with open(out, "w") as f:
        json.dump(calib, f, indent=2)
    preview = out.rsplit(".", 1)[0] + ".png"
    cv2.imwrite(preview, draw_field(frame, fm, ez))
    print(f"wrote {out} and {preview}")


if __name__ == "__main__":
    main()
