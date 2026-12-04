"""Run the whole pipeline on a stitched clip that has a calibration:
track -> teams -> link -> top-down. Optionally stitch first from a raw .insv/.mp4.

    python run.py ..\\output\\clip.mp4                       # clip.calib.json must exist
    python run.py ..\\output\\clip.mp4 --stitch-from ..\\VID_xxx.mp4 --start 60 --duration 30 \\
        --calib ..\\output\\other_clip.calib.json             # reuse a calibration from the same camera setup
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def step(script, *args):
    cmd = [sys.executable, os.path.join(HERE, script), *map(str, args)]
    print(f"\n=== {script} ===", flush=True)
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clip", help="stitched clip (output path when --stitch-from is given)")
    p.add_argument("--calib", default=None, help="default <clip>.calib.json")
    p.add_argument("--stitch-from", default=None, help="raw camera file to stitch first")
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--colors", nargs=2, default=["white", "black"])
    a = p.parse_args()

    stem = a.clip.rsplit(".", 1)[0]
    if a.stitch_from:
        args = [a.stitch_from, a.clip, "--start", a.start] + (["--duration", a.duration] if a.duration else [])
        step("stitch.py", *args)

    calib = a.calib or stem + ".calib.json"
    if not os.path.exists(calib):
        sys.exit(f"no calibration at {calib}; run calibrate.py {a.clip} first")
    if os.path.abspath(calib) != os.path.abspath(stem + ".calib.json"):
        # A calibration from another clip only applies if both were stitched with the same projection.
        with open(calib) as f, open(stem + ".geom.json") as g:
            if json.load(f)["geometry"] != json.load(g):
                sys.exit("calibration was made on a clip with different stitch settings")

    tracks = stem + "_tracks.csv"
    step("track.py", a.clip, "--calib", calib, "--out-csv", tracks)
    step("teams.py", a.clip, tracks, "--calib", calib, "--colors", *a.colors)
    step("link_tracks.py", tracks, "--calib", calib)
    step("topdown.py", tracks, "--calib", calib)


if __name__ == "__main__":
    main()
