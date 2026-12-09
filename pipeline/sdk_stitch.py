"""Stitch a whole .insv with the Insta360 Media SDK into a seamless, levelled equirectangular video.

Optical-flow stitching (no visible seam), FlowState (gyro) stabilisation and direction lock, so the
horizon is level and the heading fixed. The SDK can't trim, so it always processes the whole file
(~1.3x real time at 6912x3456 on an RTX 5070; ~0.9 GB per minute at the default 120 Mbps).
Later steps use the output with --input-format equirect.

    python sdk_stitch.py F:\\DCIM\\Camera01\\VID_xxx.insv ..\\output\\day\\VID_xxx_sdk.mp4
"""
import argparse
import glob
import os
import subprocess
import sys

from stitch import TOOLS


def find_sdk():
    """$INSTA360_SDK, else the newest MediaSDKTest.exe unpacked anywhere under the repo's tools/ folder."""
    env = os.environ.get("INSTA360_SDK", "").strip('"')
    if env:
        return env
    local = sorted(glob.glob(os.path.join(TOOLS, "**", "bin", "MediaSDKTest.exe"), recursive=True))
    return local[-1] if local else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--sdk", default=find_sdk(),
                   help="path to MediaSDKTest.exe (default: $INSTA360_SDK, else found under the repo's tools/)")
    p.add_argument("--size", default="6912x3456", help="equirectangular output size (2:1)")
    # 120 Mbps: Insta360 recommends 80-142 Mbps for 8K; every later step re-encodes from this stitch, so
    # compression lost here can't be recovered. ~0.9 GB per minute of footage.
    p.add_argument("--bitrate", type=int, default=120_000_000, help="bits per second")
    p.add_argument("--no-flowstate", action="store_true", help="skip gyro stabilisation / levelling")
    a = p.parse_args()
    if not a.sdk or not os.path.isfile(a.sdk):
        sys.exit(f"Insta360 MediaSDKTest.exe not found ({a.sdk or 'INSTA360_SDK not set, nothing under tools/'}): "
                 "unpack the Media SDK into the repo's tools/ folder or set INSTA360_SDK (see README, Installation)")

    out = os.path.abspath(a.output)
    tmp = out + ".partial.mp4"  # only a finished stitch gets the real name, so re-runs can skip it safely
    cmd = [a.sdk, "-inputs", os.path.abspath(a.input), "-output", tmp, "-stitch_type", "optflow",
           "-output_size", a.size, "-bitrate", str(a.bitrate), "-enable_h265_encoder"]
    if not a.no_flowstate:
        cmd += ["-enable_flowstate", "-enable_directionlock"]
    print(" ".join(cmd), flush=True)
    # The SDK finds its models/ folder next to the exe, so run it from there.
    r = subprocess.run(cmd, cwd=os.path.dirname(a.sdk), capture_output=True, text=True, errors="replace")
    errors = [l for l in r.stdout.splitlines() if l.startswith("error:")]
    if r.returncode != 0 or errors or not os.path.exists(tmp):
        print(r.stdout[-3000:], r.stderr[-2000:], sep="\n")
        sys.exit(f"SDK stitch failed: {errors or r.returncode}")
    os.replace(tmp, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
