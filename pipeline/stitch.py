"""Turn a recording into a flat panoramic strip of the field (an equirectangular crop).

Input is either the raw dual-fisheye .insv (--input-format dfisheye: stitched here with ffmpeg's v360, which
leaves a visible seam) or an equirectangular video already stitched by the Insta360 Media SDK
(--input-format equirect, see sdk_stitch.py: seamless and levelled). Writes <output>.geom.json describing the
projection, which every later step reads.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess

# Optional, git-ignored folder in the repo root for local copies of ffmpeg and the Insta360 Media SDK.
TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")


def find_ffmpeg():
    # $FFMPEG, then PATH, then an ffmpeg unpacked under tools/; skip candidates that don't exist.
    local = sorted(glob.glob(os.path.join(TOOLS, "**", "bin", "ffmpeg.exe"), recursive=True))
    for cand in (os.environ.get("FFMPEG", "").strip('"'), shutil.which("ffmpeg"), *local):
        if cand and os.path.isfile(cand):
            return cand
    raise SystemExit("ffmpeg not found: put it on PATH, set FFMPEG to the full path of ffmpeg.exe, "
                     "or unpack it into the repo's tools/ folder (see README, Installation)")


def crop_box(a):
    w, h = a.equi_width, a.equi_width // 2
    cx, cw = int(w * a.x0), int(w * (a.x1 - a.x0))
    cy, ch = int(h * a.y0), int(h * (a.y1 - a.y0))
    return w, h, cx, cy, cw - cw % 2, ch - ch % 2


def to_equirect(input_format, w, h, fov, yaw, pitch=0, roll=0, fps=None):
    """Filter chain from the source's video stream(s) to a w x h equirectangular frame, rotated by yaw."""
    # Drop frames before reprojecting (v360 is the slow part) for low-frame-rate analysis passes.
    rate = f"fps={fps}," if fps else ""
    if input_format == "dfisheye":
        return (f"[0:v:0][0:v:1]hstack,{rate}v360=dfisheye:e:ih_fov={fov}:iv_fov={fov}"
                f":yaw={yaw}:pitch={pitch}:roll={roll}:w={w}:h={h}")
    if yaw or pitch or roll:
        return f"[0:v:0]{rate}v360=e:e:yaw={yaw}:pitch={pitch}:roll={roll}:w={w}:h={h}"
    return f"[0:v:0]{rate}scale={w}:{h}"


def build_filter(a):
    # Equirectangular canvas, then crop to the horizon band / field region.
    w, h, cx, cy, cw, ch = crop_box(a)
    return (to_equirect(a.input_format, w, h, a.fov, a.yaw, a.pitch, a.roll, a.fps)
            + f",crop={cw}:{ch}:{cx}:{cy}[out]")


def geometry(a):
    w, h, cx, cy, cw, ch = crop_box(a)
    return {"equi_width": w, "equi_height": h, "crop_x": cx, "crop_y": cy, "crop_w": cw, "crop_h": ch,
            "fov": a.fov, "yaw": a.yaw, "input": a.input_format}


def add_projection_args(p):
    """Options that define the projection; anything that must match a calibration uses these."""
    p.add_argument("--input-format", choices=["dfisheye", "equirect"], default="dfisheye",
                   help="dfisheye: raw .insv; equirect: Insta360 Media SDK output (sdk_stitch.py)")
    p.add_argument("--fov", type=float, default=200, help="dfisheye lens FOV in degrees (200 aligned seams best)")
    p.add_argument("--yaw", type=float, default=None,
                   help="rotate the panorama so the field is centred (default 180 for dfisheye, 0 for equirect)")
    p.add_argument("--equi-width", type=int, default=6912,
                   help="width of the full 360 canvas before cropping (6912 keeps the lenses' native ~19 px/deg)")
    p.add_argument("--x0", type=float, default=0.15, help="crop left edge, fraction of panorama width")
    p.add_argument("--x1", type=float, default=0.78, help="crop right edge")
    p.add_argument("--y0", type=float, default=0.38, help="crop top edge, fraction of panorama height")
    p.add_argument("--y1", type=float, default=0.72, help="crop bottom edge")


def resolve_yaw(a):
    if a.yaw is None:
        a.yaw = 180.0 if a.input_format == "dfisheye" else 0.0
    return a


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--start", type=float, default=0, help="start time (s)")
    p.add_argument("--duration", type=float, default=None, help="clip length (s); default whole video")
    add_projection_args(p)
    p.add_argument("--pitch", type=float, default=0)
    p.add_argument("--roll", type=float, default=0)
    p.add_argument("--fps", type=float, default=None, help="output frame rate (e.g. 4 for a fast analysis pass)")
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--cpu", action="store_true", help="CPU decode and libx265 encode instead of CUDA/NVENC")
    a = resolve_yaw(p.parse_args())

    cmd = [find_ffmpeg(), "-hide_banner", "-y"]
    if not a.cpu:
        cmd += ["-hwaccel", "cuda"]
    cmd += ["-ss", str(a.start)]
    if a.duration:
        cmd += ["-t", str(a.duration)]
    cmd += ["-i", a.input, "-filter_complex", build_filter(a), "-map", "[out]"]
    if not a.no_audio:
        cmd += ["-map", "0:a?"]
    if a.cpu:
        cmd += ["-c:v", "libx265", "-crf", "20", "-preset", "medium", "-tag:v", "hvc1"]
    else:
        # HEVC rather than H.264: NVENC H.264 is limited to 4096 px wide.
        # NVENC ignores -cq here (sizes didn't change with it); constant QP is what actually controls size.
        # QP 26 is ~20x smaller than the default at 1 fps with the same person detections.
        cmd += ["-c:v", "hevc_nvenc", "-preset", "p5", "-rc", "constqp", "-qp", "26", "-tag:v", "hvc1"]
    if not a.no_audio:
        cmd += ["-c:a", "aac"]
    cmd += [a.output]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)

    # Sidecar describing the projection, so pixels can be mapped back to view angles.
    with open(a.output.rsplit(".", 1)[0] + ".geom.json", "w") as f:
        json.dump(geometry(a), f, indent=2)


if __name__ == "__main__":
    main()
