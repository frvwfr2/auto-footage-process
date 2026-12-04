"""Automatic field calibration strategies, used by process_games.py.

All methods return a homography H mapping level-ground coordinates (in camera heights, see geometry.py) to field
metres. They assume a level camera (true for Insta360 SDK stitches with FlowState + direction lock) at a known
height above flat ground.

  rotation  - same spot as a reference calibration: measure the camera rotation from distant scenery.
  line      - a painted near sideline (white chalk or blue paint) gives the direction and distance of the field;
              the camera height gives scale; teams lining up on the goal lines between points fix the position
              along the sideline.
  density   - no usable lines (e.g. turf with several sports' markings): place the field rectangle where running
              players are densest.
"""
import cv2
import numpy as np
import pandas as pd

import auto_calibrate as ac
from geometry import FieldMap


def field_homography(corners_g, L, W):
    """H from the four ground corners (near-left, near-right, far-right, far-left; camera heights)."""
    H, _ = cv2.findHomography(np.asarray(corners_g, float), np.array([(0, 0), (L, 0), (L, W), (0, W)], float), 0)
    return H


def ground_points(geo, dets):
    """Foot points of detections in ground coordinates (camera heights); rows behind/above the horizon dropped."""
    gx, gy = geo.pixel_to_ground(((dets.x1 + dets.x2) / 2).values, dets.y2.values)
    return dets.assign(gx=gx, gy=gy).dropna(subset=["gx", "gy"])


# --- rotation --------------------------------------------------------------------------------------------------

def by_rotation(img, geo, ref_calib_path, ref_img, min_inliers=30, min_ratio=0.08):
    """Returns (H, info) or (None, info) when the scenery doesn't match well enough (camera elsewhere)."""
    ref = FieldMap.load(ref_calib_path)
    R, n_in, n_match, med = ac.align_rotation(ref_img, ref.geo, img, geo)
    info = {"inliers": n_in, "matches": n_match, "median_error_deg": round(med, 4),
            "rotation_deg": round(float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))), 3)}
    if n_in < min_inliers or n_in < min_ratio * max(n_match, 1):
        return None, info
    return ac.transfer_by_rotation(ref, geo, R, ref.length, ref.width), info


# --- painted sideline ------------------------------------------------------------------------------------------

def find_sideline(img, geo, colors=("white", "blue"), min_px=8000, min_len_h=10.0, dist_h=(0.2, 4.0)):
    """Best plausible near sideline over the given paint colours, or None.
    Returns dict(left, dir, normal, color, px, resid)."""
    best = None
    for color in colors:
        ac.LINE_COLOR = color
        try:
            left, right, n, n_px, resid = ac.fit_sideline(img, geo)
        except SystemExit:
            continue
        length = np.linalg.norm(right - left)
        dist = abs(left @ n)
        ok = n_px >= min_px and length >= min_len_h and dist_h[0] <= dist <= dist_h[1]
        print(f"  {color} line: {n_px} px, length {length:.1f} h, {dist:.2f} h from camera"
              + ("" if ok else " (rejected)"))
        if ok and (best is None or n_px > best["px"]):
            best = {"left": left, "dir": (right - left) / length, "normal": n, "color": color, "px": n_px,
                    "resid": float(resid)}
    ac.LINE_COLOR = "white"
    return best


def from_sideline(line, height_m, L, W, camera_x_m=None):
    """Field corners from the sideline, with the camera camera_x_m metres along it from the left corner
    (default: the camera is at midfield)."""
    k = height_m
    d, n = line["dir"], line["normal"]
    foot = line["left"] - np.dot(line["left"], d) * d  # camera's perpendicular foot on the sideline
    left = foot - d * ((L / 2 if camera_x_m is None else camera_x_m) / k)
    right = left + d * L / k
    return field_homography([left, right, right + n * W / k, left + n * W / k], L, W)


def lineup_shift(fm, dets_list, L, W, ez):
    """Metres to add to field x so the two goal-line lineups (teams standing still before the pull, 2*ez apart
    from the field ends) are centred on the goal lines. None if no clear pair of lineups is found."""
    from find_play import frame_features
    xs = []
    for d in dets_list:
        fx, fy = fm.pixel_to_field(((d.x1 + d.x2) / 2).values, d.y2.values)
        d = d.assign(field_x=fx, field_y=fy)
        feat = frame_features(d, L, W, 2.0, 8.0, 1.0)
        feat["p90_s"] = feat.p90.rolling(6, center=True, min_periods=1).mean()
        quiet = set(feat.index[(feat.p90_s < 1.2) & (feat.n >= 10)])  # still, with a full field of people
        w = d[d.frame.isin(quiet) & d.field_y.between(2, W + 8) & d.field_x.between(-40, L + 40)]
        xs.append(w.field_x.values)
    x = np.concatenate(xs) if xs else np.array([])
    if len(x) < 200:
        return None
    edges = np.arange(-40, L + 42, 2.0)
    hist = np.convolve(np.histogram(x, bins=edges)[0], np.ones(3), "same")
    gap = L - 2 * ez
    cands = [(hist[i] + hist[j], edges[i] + 1, edges[j] + 1) for i in range(len(hist)) for j in range(i, len(hist))
             if abs((edges[j] - edges[i]) - gap) <= 6]
    if not cands:
        return None
    _, a, b = max(cands)
    shift = L / 2 - (a + b) / 2
    return shift if abs(shift) <= 40 else None


def shift_field_x(H, dx):
    """Compose H with a translation of dx metres along the field's length."""
    return np.array([[1, 0, dx], [0, 1, 0], [0, 0, 1]], float) @ np.asarray(H, float)


# --- running-player density ------------------------------------------------------------------------------------

def from_density(geo, dets_list, height_m, L, W, max_range_m=150.0):
    """Place an L x W rectangle (any orientation) to contain the most running people. Returns (H, share)."""
    pts = []
    for d in dets_list:
        g = ground_points(geo, d)
        g = g.assign(mx=g.gx * height_m, my=g.gy * height_m)
        g = g[np.hypot(g.mx, g.my) < max_range_m]
        by_frame = {f: x[["mx", "my"]].values for f, x in g.groupby("frame")}
        for f, a in by_frame.items():
            b = by_frame.get(f + 1)
            if b is None or not len(a) or not len(b):
                continue
            step = np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1)).min(1)
            pts.append(a[(step > 3.0) & (step < 9.0)])  # 3-9 m/s at 1 fps: running, not standing or a mismatch
    P = np.concatenate(pts) if pts else np.zeros((0, 2))
    if len(P) < 500:
        return None, 0.0
    nl, nw = int(round(L)), int(round(W))
    best = None
    for ang in np.arange(0, 180, 2):
        t = np.radians(ang)
        u, v = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
        pu, pv = P @ u, P @ v
        H2, ue, ve = np.histogram2d(pu, pv, bins=[np.arange(pu.min(), pu.max() + 2), np.arange(pv.min(), pv.max() + 2)])
        S = np.pad(H2.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        if S.shape[0] <= nl or S.shape[1] <= nw:
            continue
        win = S[nl:, nw:] - S[:-nl, nw:] - S[nl:, :-nw] + S[:-nl, :-nw]
        i, j = np.unravel_index(np.argmax(win), win.shape)
        if best is None or win[i, j] > best[0]:
            best = (win[i, j], ue[i] * u + ve[j] * v, u, v)
    if best is None:
        return None, 0.0
    count, o, u, v = best
    c = np.array([o, o + L * u, o + L * u + W * v, o + W * v]) / height_m
    if np.linalg.norm(c[[2, 3]].mean(0)) < np.linalg.norm(c[[0, 1]].mean(0)):
        c = c[[2, 3, 0, 1]]  # field y = 0 on the side nearer the camera
    return field_homography(c, L, W), float(count / len(P))


def load_dets(paths):
    return [pd.read_csv(p) for p in paths]
