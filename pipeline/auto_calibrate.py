"""Automatic field calibration for fields with a chalked near sideline.

Builds a player-free background (median of frames spread over the recording), finds the white chalk,
projects it onto the ground plane, and fits the near sideline with RANSAC. The ends of that line are the
near corners; with the standard field length and width this fixes the whole field (and the camera height,
printed as a sanity check: a pole-mounted camera is typically 2-6 m).

Assumes: the longest straight chalk line is the near sideline and is visible corner to corner; flat ground;
camera roughly level. Check the preview image. For cone-only fields use calibrate.py (clicking).

    python auto_calibrate.py F:\\DCIM\\Camera01\\VID_xxx.insv --out ..\\output\\x\\VID_xxx_1fps.calib.json
"""
import argparse
import json
import os
import subprocess
import tempfile

import cv2
import numpy as np

from calibrate import FIELDS, draw_field, fit_homography
from geometry import FieldMap, Geometry
from stitch import add_projection_args, find_ffmpeg, geometry, resolve_yaw, to_equirect


def duration(path):
    ffmpeg = find_ffmpeg()
    ffprobe = os.path.join(os.path.dirname(ffmpeg), "ffprobe" + os.path.splitext(ffmpeg)[1])
    return float(subprocess.run([ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                                capture_output=True, text=True, check=True).stdout.strip())


def background(source, geom, n_frames):
    """Median of n_frames spread over the recording, in the projection described by geom (a .geom.json dict)."""
    w, h = geom["equi_width"], geom["equi_height"]
    crop = f"crop={geom['crop_w']}:{geom['crop_h']}:{geom['crop_x']}:{geom['crop_y']}"
    flt = to_equirect(geom.get("input", "dfisheye"), w, h, geom.get("fov", 200), geom["yaw"]) + "," + crop
    dur = duration(source)
    frames = []
    with tempfile.TemporaryDirectory() as tmp:
        for k, t in enumerate(np.linspace(0.05 * dur, 0.95 * dur, n_frames)):
            out = os.path.join(tmp, f"{k}.png")
            subprocess.run([find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{t:.2f}",
                            "-i", source, "-filter_complex", flt, "-frames:v", "1", out], check=True)
            frames.append(cv2.imread(out))
    return np.median(np.stack(frames), 0).astype(np.uint8)


LINE_COLOR = "white"  # set from --line-color


def fit_sideline(img, geo, max_range=60.0, seed=0, to_ground=None):
    """Near sideline from the painted line (white chalk, or blue paint with --line-color blue).
    to_ground maps pixels to ground coords (default: level camera)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if LINE_COLOR == "blue":
        blue = ((hsv[..., 0] >= 95) & (hsv[..., 0] <= 125) & (hsv[..., 1] >= 40) & (hsv[..., 2] >= 60)).astype(np.uint8)
        # Paint lines are thin; drop large solid blue areas (tents, tarps, shirts) that would win the RANSAC.
        solid = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        solid = cv2.dilate(solid, np.ones((15, 15), np.uint8))
        white = (blue > 0) & (solid == 0)
    else:
        white = (hsv[..., 1] < 45) & (hsv[..., 2] > 185)
    horizon = int(geo.angles_to_pixel(0, np.radians(-1.0))[1])
    white[:horizon] = False  # ground only
    if LINE_COLOR == "white" and white.sum() < 8000:
        # Overcast: chalk is far below 185 but still clearly brighter than the grass around it.
        v = hsv[..., 2]
        grass = cv2.medianBlur(v, 41).astype(int)
        white = (hsv[..., 1] < 55) & (v.astype(int) > grass + 30) & (v > 110)
        white[:horizon] = False
    ys, xs = np.nonzero(white)
    gx, gy = (to_ground or geo.pixel_to_ground)(xs, ys)
    ok = np.isfinite(gx) & (np.hypot(gx, gy) < max_range)
    P = np.stack([gx[ok], gy[ok]], 1)
    if len(P) < 200:
        raise SystemExit("not enough chalk found")
    rng = np.random.default_rng(seed)
    best = (0, None)
    rad = np.hypot(*P.T)
    for _ in range(3000):
        a, b = P[rng.choice(len(P), 2, replace=False)]
        d = b - a
        if np.linalg.norm(d) < 1:
            continue
        d /= np.linalg.norm(d)
        inl = np.abs((P - a) @ np.array([-d[1], d[0]])) < 0.04 + 0.01 * rad
        if inl.sum() > best[0]:
            best = (inl.sum(), inl)
    Q = P[best[1]]
    c = Q.mean(0)
    d = np.linalg.eigh(np.cov((Q - c).T))[1][:, 1]
    if d[0] < 0:
        d = -d  # d points left -> right as seen from the camera
    n = np.array([-d[1], d[0]])
    if c @ n < 0:
        n = -n  # n points away from the camera, into the field
    s = (Q - c) @ d
    lo, hi = np.percentile(s, 0.2), np.percentile(s, 99.8)
    resid = ((Q - c) @ n).std()
    return c + lo * d, c + hi * d, n, len(Q), resid


def rays(geo, u, v):
    """Unit view directions (x right, y up, z forward) for pixels."""
    yaw, pitch = geo.pixel_to_angles(u, v)
    return np.stack([np.cos(pitch) * np.sin(yaw), np.sin(pitch), np.cos(pitch) * np.cos(yaw)], -1)


def align_rotation(img_ref, geo_ref, img, geo, ratio=0.75):
    """Camera rotation between two recordings from about the same spot: match SIFT features (mostly distant
    trees and buildings, where only rotation matters) and solve for R with v_img = R @ v_ref (Kabsch + RANSAC).
    Each image is read with its own projection, so an ffmpeg-stitched reference works with an SDK recording."""
    sift = cv2.SIFT_create(nfeatures=8000)
    gray = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    k1, d1 = sift.detectAndCompute(gray(img_ref), None)
    k2, d2 = sift.detectAndCompute(gray(img), None)
    matches = [m for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2) if m.distance < ratio * n.distance]
    p1 = np.array([k1[m.queryIdx].pt for m in matches])
    p2 = np.array([k2[m.trainIdx].pt for m in matches])
    a, b = rays(geo_ref, *p1.T), rays(geo, *p2.T)

    def kabsch(x, y):
        u, _, vt = np.linalg.svd(y.T @ x)
        s = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
        return u @ s @ vt

    rng = np.random.default_rng(0)
    best = None
    tol = np.radians(0.15)
    for _ in range(2000):
        idx = rng.choice(len(a), 3, replace=False)
        R = kabsch(a[idx], b[idx])
        err = np.arccos(np.clip(np.sum((a @ R.T) * b, 1), -1, 1))
        inl = err < tol
        if best is None or inl.sum() > best[1].sum():
            best = (R, inl)
    R = kabsch(a[best[1]], b[best[1]])
    err = np.degrees(np.arccos(np.clip(np.sum((a[best[1]] @ R.T) * b[best[1]], 1), -1, 1)))
    return R, int(best[1].sum()), len(a), float(np.median(err))


def transfer_by_rotation(ref, geo, R, L, W, shift=(0.0, 0.0), margin=10.0):
    """Homography (this recording's level-ground coords -> field) from the reference calibration and the
    rotation between the cameras: field -> ref ground (+ shift, if the camera also moved) -> ref ray -> R
    -> this ray -> this ground."""
    fx, fy = np.meshgrid(np.linspace(-margin, L + margin, 15), np.linspace(0, W + margin, 7))
    f = np.stack([fx.ravel(), fy.ravel()], -1)
    g = cv2.perspectiveTransform(f.reshape(-1, 1, 2), ref.Hinv).reshape(-1, 2) + np.asarray(shift)
    v = np.stack([g[:, 0], -np.ones(len(g)), g[:, 1]], -1)  # camera height 1, y up
    v = v @ R.T
    ok = v[:, 1] < -1e-3
    gn = np.stack([v[ok, 0] / -v[ok, 1], v[ok, 2] / -v[ok, 1]], -1)
    H, _ = cv2.findHomography(gn, f[ok], 0)
    return H


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="raw dual-fisheye recording")
    p.add_argument("--out", required=True, help="calibration json (name it <analysis clip>.calib.json, e.g. VID_xxx_1fps.calib.json)")
    p.add_argument("--field", choices=FIELDS, default="usau")
    p.add_argument("--frames", type=int, default=7)
    p.add_argument("--reference", default=None,
                   help="calibration of the same field from another recording; only this recording's near "
                        "sideline is fitted (for when the far chalk is too faint, or the camera was turned)")
    p.add_argument("--assume-height", type=float, default=None,
                   help="camera height (m) to use when the sideline's far end can't be found")
    p.add_argument("--line-color", choices=["white", "blue"], default="white",
                   help="colour of the painted near sideline")
    p.add_argument("--rotation-only", action="store_true",
                   help="with --reference: skip the chalk sideline (fields not lined in white, e.g. painted blue) and "
                        "transfer the reference calibration by the camera rotation alone")
    p.add_argument("--camera-x", type=float, default=None,
                   help="with --assume-height (no --reference): metres along the sideline from the left corner to "
                        "the camera; use on sloped fields, where the distant chalk ends mislead")
    p.add_argument("--reference-source", default=None,
                   help="with --reference: the reference's raw recording. Measures the full camera rotation "
                        "(turn and tilt) from distant scenery instead of fitting the sideline; preferred")
    # Must match the stitch settings of the clips this calibration is used with (analyze_all.ps1).
    add_projection_args(p)
    p.set_defaults(y1=0.78)
    p.add_argument("--geom", default=None, help="take the projection from this .geom.json instead")
    a = resolve_yaw(p.parse_args())
    global LINE_COLOR
    LINE_COLOR = a.line_color

    if a.geom:
        with open(a.geom) as f:
            geom = json.load(f)
    else:
        geom = geometry(a)
    geo = Geometry(geom)
    img = background(a.source, geom, a.frames)
    L, W, ez = FIELDS[a.field]
    corners_f = [(0, 0), (L, 0), (L, W), (0, W)]

    if a.reference and a.reference_source:
        # Camera turned and/or tilted on the same spot: measure the rotation against the reference
        # recording's background and carry its calibration through it (exact for a pure rotation).
        ref = FieldMap.load(a.reference)
        with open(a.reference) as f:
            ref_geom = json.load(f)["geometry"]
        ref_img = background(a.reference_source, ref_geom, a.frames)
        R, n_in, n_match, med = align_rotation(ref_img, ref.geo, img, geo)
        ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
        print(f"rotation vs reference: {ang:.2f} deg ({n_in}/{n_match} feature matches agree, "
              f"median error {med:.3f} deg)")
        # Did the camera also move? Level the chalk with R, fit the near sideline in the reference's ground
        # frame and shift the field by the difference in its distance from the camera.
        def derotated_ground(u, v):
            r = rays(geo, u, v) @ R  # = R.T @ ray: back into the reference camera's orientation
            with np.errstate(divide="ignore", invalid="ignore"):
                ok = r[:, 1] < -1e-3
                return (np.where(ok, r[:, 0] / -r[:, 1], np.nan), np.where(ok, r[:, 2] / -r[:, 1], np.nan))
        ref_line = cv2.perspectiveTransform(np.array([[[0, 0]], [[L, 0]]], float), ref.Hinv).reshape(-1, 2)
        rd = (ref_line[1] - ref_line[0]) / np.linalg.norm(ref_line[1] - ref_line[0])
        rn = np.array([-rd[1], rd[0]])
        rn *= np.sign(rn @ ref_line[0]) if rn @ ref_line[0] else 1  # away from the camera
        ref_len = np.linalg.norm(ref_line[1] - ref_line[0])  # sideline length in reference camera heights
        H = None
        shift = np.zeros(2)
        try:
            if a.rotation_only:
                raise SystemExit("rotation only")
            left, right, nn, n_px, resid = fit_sideline(img, geo, to_ground=derotated_ground)
            length = np.linalg.norm(right - left)
            print(f"near sideline after levelling: {n_px} chalk px, residual {resid:.3f} h, "
                  f"{abs(left @ nn):.3f} h from camera, length {length:.2f} h (reference {ref_len:.2f} h)")
            d = (right - left) / length
            if abs(length / ref_len - 1) < 0.06:
                # Whole sideline found: its length fixes the scale (handles a camera that moved or
                # changed height).
                k = L / length
                how = f"both chalk ends, camera height {k:.2f} m"
            else:
                # Only trust the left end (where the chalk starts) and the line's direction; assume the
                # camera is at the reference's height.
                k = L / ref_len
                right = left + d * L / k
                how = (f"left chalk end + line direction (length {length:.2f} h unreliable), "
                       f"assuming the reference camera height {k:.2f} m")
            if a.assume_height:
                k = a.assume_height
                right = left + d * L / k
                how = f"left chalk end + line direction, camera height {k:.2f} m (--assume-height)"
            corners_ref = [left, right, right + nn * W / k, left + nn * W / k]
            v = np.array([[g[0], -1.0, g[1]] for g in corners_ref]) @ R.T
            gn = np.stack([v[:, 0] / -v[:, 1], v[:, 2] / -v[:, 1]], -1)
            H, _ = cv2.findHomography(gn, np.array(corners_f, float), 0)
            print(f"field from the levelled sideline: {how}")
        except SystemExit as e:
            print("rotation only (--rotation-only)" if a.rotation_only
                  else f"no chalk sideline found ({e}); assuming the camera only rotated")
        if H is None:
            H = transfer_by_rotation(ref, geo, R, L, W, shift)
        fm = FieldMap(geo, H, L, W)
        pixels = [tuple(float(v[0]) for v in fm.field_to_pixel(x, y)) for x, y in corners_f]
        calib = {"geometry": geom, "homography": H.tolist(),
                 "field": {"type": a.field, "length": L, "width": W, "endzone": ez},
                 "points": [{"pixel": list(px), "field": list(f)} for px, f in zip(pixels, corners_f)],
                 "auto": {"method": f"rotation vs {os.path.basename(a.reference)}",
                          "rotation_deg": round(float(ang), 3), "rotation": np.round(R, 6).tolist(),
                          "matches": [n_in, n_match], "median_error_deg": round(med, 4)}}
        with open(a.out, "w") as f:
            json.dump(calib, f, indent=2)
        preview = a.out.rsplit(".", 1)[0] + ".png"
        cv2.imwrite(preview, draw_field(img, fm, ez))
        print(f"wrote {a.out} and {preview}")
        return

    left, right, n, n_px, resid = fit_sideline(img, geo)
    d = (right - left) / np.linalg.norm(right - left)
    if a.reference:
        # Same field, camera turned or nudged: keep the reference field's corners relative to the sideline
        # and to the camera's perpendicular foot on it, and place them on this recording's fitted line.
        ref = FieldMap.load(a.reference)
        ref_g = cv2.perspectiveTransform(np.array(corners_f, float).reshape(-1, 1, 2), ref.Hinv).reshape(-1, 2)
        rd = (ref_g[1] - ref_g[0]) / np.linalg.norm(ref_g[1] - ref_g[0])
        rn = np.array([-rd[1], rd[0]]) * np.sign(np.dot(ref_g[3] - ref_g[0], [-rd[1], rd[0]]))
        ref_foot = ref_g[0] - np.dot(ref_g[0], rd) * rd  # camera's perpendicular foot on the ref sideline
        foot = left - np.dot(left, d) * d
        corners_g = [foot + np.dot(g - ref_foot, rd) * d + np.dot(g - ref_foot, rn) * n for g in ref_g]
        k = L / np.linalg.norm(ref_g[1] - ref_g[0])
        print(f"sideline: {n_px} chalk px, residual {resid:.3f} h, {np.linalg.norm(foot):.3f} h from camera, "
              f"turned {np.degrees(np.arctan2(d[1], d[0]) - np.arctan2(rd[1], rd[0])):+.2f} deg vs reference")
    else:
        length_h = np.linalg.norm(right - left)
        k = L / length_h  # metres per camera height
        print(f"sideline: {n_px} chalk px, residual {resid:.3f} h, length {length_h:.2f} h -> camera height {k:.2f} m")
        if a.assume_height:
            # Take the scale from the known camera height. On a sloped field the distant chalk ends look further
            # away than they are, so with --camera-x the field is placed relative to the camera instead.
            k = a.assume_height
            if a.camera_x is not None:
                foot = left - np.dot(left, d) * d  # camera's perpendicular foot on the sideline
                left = foot - d * (a.camera_x / k)
            right = left + d * L / k
            print(f"using camera height {k:.2f} m (--assume-height)"
                  + (f", camera {a.camera_x:.1f} m along the sideline from the left corner" if a.camera_x is not None
                     else ", field starting at the left chalk end"))
        elif not 1.5 < k < 8:
            print("WARNING: implausible camera height; the chalk line may not be a full sideline "
                  "(use --assume-height, or --reference with a good calibration of the same field)")
        corners_g = [left, right, right + n * W / k, left + n * W / k]
    pixels = [tuple(float(v) for v in geo.ground_to_pixel(g[0], g[1])) for g in corners_g]
    H = fit_homography(geo, pixels, corners_f)
    calib = {"geometry": geom, "homography": H.tolist(),
             "field": {"type": a.field, "length": L, "width": W, "endzone": ez},
             "points": [{"pixel": list(px), "field": list(f)} for px, f in zip(pixels, corners_f)],
             "auto": {"method": "chalk sideline" + (f" + reference {os.path.basename(a.reference)}" if a.reference else ""),
                      "camera_height_m": round(float(k), 2),
                      "sideline_residual_h": round(float(resid), 4)}}
    with open(a.out, "w") as f:
        json.dump(calib, f, indent=2)
    preview = a.out.rsplit(".", 1)[0] + ".png"
    cv2.imwrite(preview, draw_field(img, FieldMap(geo, H, L, W), ez))
    print(f"wrote {a.out} and {preview}")


if __name__ == "__main__":
    main()
