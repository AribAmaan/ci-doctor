"""AWS Lambda lightweight GitHub webhook receiver.

Validates HMAC-SHA256 signatures at the edge and forwards failed `workflow_run`
events to the ECS Fargate CI Doctor service so Fargate tasks are shielded from noise.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import urllib.request
from typing import Any


def _verify_sig(body: bytes, secret: str, header_sig: str) -> bool:
    if not secret:
        return False  # fail closed: never forward unsigned traffic when the secret is not configured
    if not header_sig.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header_sig)


def lambda_handler(event: dict[str, Any], _context: Any) -> dict[str, Any]:
    headers = {k.lower(): v for k, v in (event.get("headers") or {}).items()}
    raw_body = (event.get("body") or "").encode("utf-8")
    secret = os.environ.get("GITHUB_WEBHOOK_SECRET", "")

    if not _verify_sig(raw_body, secret, headers.get("x-hub-signature-256", "")):
        return {"statusCode": 401, "body": json.dumps({"error": "Invalid signature"})}

    if headers.get("x-github-event") != "workflow_run":
        return {"statusCode": 200, "body": json.dumps({"ignored": True})}

    payload = json.loads(raw_body.decode("utf-8"))
    run = payload.get("workflow_run", {})
    if payload.get("action") != "completed" or run.get("conclusion") != "failure":
        return {"statusCode": 200, "body": json.dumps({"ignored": True})}

    target_url = os.environ["CI_DOCTOR_ECS_ENDPOINT"].rstrip("/") + "/webhooks/github"
    req = urllib.request.Request(
        target_url,
        data=raw_body,
        headers={
            "Content-Type": "application/json",
            "X-GitHub-Event": "workflow_run",
            "X-Hub-Signature-256": headers.get("x-hub-signature-256", ""),
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return {"statusCode": resp.status, "body": resp.read().decode("utf-8")}
