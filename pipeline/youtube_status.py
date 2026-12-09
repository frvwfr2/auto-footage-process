"""Show YouTube's own view of uploaded videos: processing status, errors and warnings, and the video/audio
streams it found in the file. Useful when an upload plays wrongly (e.g. sound but a frozen picture).

Needs read-only access to the channel, which the upload login doesn't have: the first run opens a browser to
approve it (same OAuth client as youtube_upload.py; the token is kept separately in youtube_status_token.json).

    python youtube_status.py BiKVvLZDNF8 fUoO-GQOREA
    python youtube_status.py https://youtu.be/BiKVvLZDNF8
"""
import argparse
import os
import re

from youtube_upload import CONFIG_DIR

SCOPES = ["https://www.googleapis.com/auth/youtube.readonly"]


def credentials():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    token = os.path.join(CONFIG_DIR, "youtube_status_token.json")
    creds = Credentials.from_authorized_user_file(token, SCOPES) if os.path.exists(token) else None
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
    if not creds or not creds.valid:
        flow = InstalledAppFlow.from_client_secrets_file(os.path.join(CONFIG_DIR, "client_secret.json"), SCOPES)
        creds = flow.run_local_server(port=0)
    with open(token, "w") as f:
        f.write(creds.to_json())
    return creds


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("videos", nargs="+", help="video ids or youtu.be / youtube.com links")
    a = p.parse_args()
    ids = [re.search(r"([\w-]{11})(?:[?&].*)?$", v).group(1) for v in a.videos]

    from googleapiclient.discovery import build
    yt = build("youtube", "v3", credentials=credentials())
    resp = yt.videos().list(part="snippet,status,processingDetails,fileDetails,suggestions",
                            id=",".join(ids)).execute()
    found = {item["id"] for item in resp.get("items", [])}
    for vid in ids:
        if vid not in found:
            print(f"== {vid}: not found (deleted, or not on this account's channel)")
    for item in resp.get("items", []):
        print(f"== {item['id']}: {item['snippet']['title']}")
        print(f"   upload {item['status'].get('uploadStatus')}, privacy {item['status'].get('privacyStatus')}"
              + (f", failure {item['status']['failureReason']}" if item["status"].get("failureReason") else "")
              + (f", rejected {item['status']['rejectionReason']}" if item["status"].get("rejectionReason") else ""))
        pd = item.get("processingDetails", {})
        prog = pd.get("processingProgress", {})
        print(f"   processing {pd.get('processingStatus')}"
              + (f" ({prog.get('partsProcessed')}/{prog.get('partsTotal')} parts, "
                 f"~{int(prog.get('timeLeftMs', 0)) // 60000} min left)" if prog else "")
              + (f", failed: {pd['processingFailureReason']}" if pd.get("processingFailureReason") else ""))
        fd = item.get("fileDetails", {})
        for s in fd.get("videoStreams", []):
            print(f"   video stream: {s.get('widthPixels')}x{s.get('heightPixels')} {s.get('frameRateFps')} fps "
                  f"{s.get('codec')} {int(s.get('bitrateBps', 0)) / 1e6:.0f} Mbps")
        for s in fd.get("audioStreams", []):
            print(f"   audio stream: {s.get('codec')} {s.get('channelCount')} ch")
        if fd.get("durationMs"):
            print(f"   duration {int(fd['durationMs']) / 60000:.1f} min, container {fd.get('container')}")
        sg = item.get("suggestions", {})
        for k in ("processingErrors", "processingWarnings", "processingHints"):
            if sg.get(k):
                print(f"   {k}: {', '.join(sg[k])}")
        if not fd and not pd:
            print("   (no file/processing details returned)")


if __name__ == "__main__":
    main()
