"""Google sign-in. NOT run in the development sandbox (needs a browser and your own Google Cloud project).

Scopes are the narrowest that work:
  gmail.modify         - read mail, apply labels, create drafts. Google has no draft-only scope: this one can
                         technically send as well, which is why NOTHING in this project ever calls a send method
                         (tests/test_google_clients.py fails if one is added).
  calendar.app.created - create ONE secondary calendar and manage events only on calendars this app created.
                         Your main calendar is not touched.
Keep secrets/ out of Git (it is in .gitignore).
"""
from __future__ import annotations

import os
from pathlib import Path

SCOPES = ["https://www.googleapis.com/auth/gmail.modify", "https://www.googleapis.com/auth/calendar.app.created"]


def get_credentials(client_secret: str = "secrets/credentials.json", token: str = "secrets/token.json"):
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    creds = Credentials.from_authorized_user_file(token, SCOPES) if Path(token).exists() else None
    if creds and not creds.valid and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except Exception:                                 # noqa: BLE001 - e.g. the 7-day testing-mode expiry
            creds = None
    if not creds or not creds.valid:
        flow = InstalledAppFlow.from_client_secrets_file(client_secret, SCOPES)
        creds = flow.run_local_server(port=0, open_browser=False)      # prints a URL to open in your browser
    Path(token).parent.mkdir(parents=True, exist_ok=True)
    Path(token).write_text(creds.to_json())
    os.chmod(token, 0o600)
    return creds


def build_services(creds):
    from googleapiclient.discovery import build
    return (build("gmail", "v1", credentials=creds, cache_discovery=False),
            build("calendar", "v3", credentials=creds, cache_discovery=False))
