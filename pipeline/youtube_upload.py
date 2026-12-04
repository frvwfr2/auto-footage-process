"""Upload a finished game video to YouTube (YouTube Data API v3, resumable upload).

One-time setup (see README "YouTube upload"): create a Google Cloud project, enable "YouTube Data API v3",
create an OAuth client of type "Desktop app", download its JSON as client_secret.json. The first upload opens a
browser to sign in and approve; the token is then cached so later uploads run unattended.

    python youtube_upload.py ..\\output\\20261015_sdk\\game_20261015_sdk.mp4 --title "Game 2026-10-15"

Prints the video URL. Exits non-zero if the upload did not complete, so callers can keep their files.
Note: uploads from an API project that hasn't passed Google's audit are forced to private. You can make them
public/unlisted by hand in YouTube Studio, or request the audit for your project.
"""
import argparse
import os
import sys
import time

CONFIG_DIR = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "auto-footage-process")
SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def credentials(client_secret, token_path):
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    creds = Credentials.from_authorized_user_file(token_path, SCOPES) if os.path.exists(token_path) else None
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
    if not creds or not creds.valid:
        if not os.path.exists(client_secret):
            sys.exit(f"no OAuth client file at {client_secret} (see the one-time setup in --help)")
        creds = InstalledAppFlow.from_client_secrets_file(client_secret, SCOPES).run_local_server(port=0)
    os.makedirs(os.path.dirname(token_path), exist_ok=True)
    with open(token_path, "w") as f:
        f.write(creds.to_json())
    return creds


def upload(path, title, description="", privacy="private", tags=(), client_secret=None, token_path=None):
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaFileUpload

    client_secret = client_secret or os.path.join(CONFIG_DIR, "client_secret.json")
    token_path = token_path or os.path.join(CONFIG_DIR, "youtube_token.json")
    yt = build("youtube", "v3", credentials=credentials(client_secret, token_path))
    body = {"snippet": {"title": title[:100], "description": description, "tags": list(tags),
                        "categoryId": "17"},  # 17 = Sports
            "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": False}}
    media = MediaFileUpload(path, chunksize=64 * 1024 * 1024, resumable=True, mimetype="video/mp4")
    req = yt.videos().insert(part="snippet,status", body=body, media_body=media)
    resp, retries, last_pct = None, 0, -1
    while resp is None:
        try:
            status, resp = req.next_chunk()
            if status and int(status.progress() * 100) // 10 != last_pct:
                last_pct = int(status.progress() * 100) // 10
                print(f"uploaded {status.progress():.0%}", flush=True)
        except HttpError as e:
            if e.resp.status not in (500, 502, 503, 504) or retries >= 8:
                raise
            retries += 1
            time.sleep(min(2 ** retries, 60))
        except (ConnectionError, TimeoutError, OSError):
            if retries >= 8:
                raise
            retries += 1
            time.sleep(min(2 ** retries, 60))
    return resp["id"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--title", required=True)
    p.add_argument("--description", default="")
    p.add_argument("--privacy", choices=["private", "unlisted", "public"], default="private")
    p.add_argument("--client-secret", default=None, help=f"default {CONFIG_DIR}\\client_secret.json")
    a = p.parse_args()
    vid = upload(a.video, a.title, a.description, a.privacy, client_secret=a.client_secret)
    print(f"https://youtu.be/{vid}")


if __name__ == "__main__":
    main()
