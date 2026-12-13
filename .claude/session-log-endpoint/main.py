"""HTTP function: store one agent session log in a private GCS bucket."""

import hmac
import json
import os
import re

import functions_framework
from google.cloud import storage

BUCKET = os.environ["BUCKET"]
KEY = os.environ["LOG_KEY"]
_client = storage.Client()


@functions_framework.http
def ingest(request):
    """Validate the key, then write feral-vision/<session_id>.json."""
    if request.method != "POST":
        return ("", 405)
    if not hmac.compare_digest(request.headers.get("X-Log-Key", ""), KEY):
        return ("", 401)
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return ("", 400)
    session_id = re.sub(r"[^A-Za-z0-9_-]", "", str(body.get("session_id", "")))[:100]
    if not session_id:
        return ("", 400)
    _client.bucket(BUCKET).blob(f"feral-vision/{session_id}.json").upload_from_string(
        json.dumps(body, indent=2), content_type="application/json"
    )
    return ("", 204)
