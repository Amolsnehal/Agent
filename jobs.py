from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any

import httpx
from langchain_core.tools import tool

ARBEITNOW_URL = "https://www.arbeitnow.com/api/job-board-api"


def _clean(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return re.sub(r"<[^>]+>", " ", value).strip()


def normalize_job(raw: dict[str, Any]) -> dict[str, Any]:
    url = str(raw.get("url") or "")
    stable_id = str(raw.get("slug") or raw.get("id") or url)
    if not stable_id:
        stable_id = hashlib.sha256(
            f"{raw.get('title')}|{raw.get('company_name')}|{raw.get('location')}".encode()
        ).hexdigest()
    tags = raw.get("tags", [])
    if not isinstance(tags, list):
        tags = []
    remote_value = raw.get("remote", False)
    remote = remote_value if isinstance(remote_value, bool) else str(remote_value).lower() in {
        "true", "yes", "1",
    }
    return {
        "id": stable_id,
        "title": _clean(raw.get("title")) or "Untitled role",
        "company": _clean(raw.get("company_name")) or "Unknown",
        "location": _clean(raw.get("location")) or "Unspecified",
        "description": _clean(raw.get("description")),
        "url": url,
        "posted_at": str(raw.get("created_at")) if raw.get("created_at") else None,
        "remote": remote,
        "tags": [str(tag) for tag in tags if tag],
        "salary_text": None,
    }


@tool
def search_jobs(query: str, location: str, page: int = 1) -> str:
    """Search real job postings by role and location. Pages start at 1; use pages 1-3."""
    page = max(1, min(int(page), 3))
    try:
        response = httpx.get(
            ARBEITNOW_URL,
            params={"page": page},
            timeout=httpx.Timeout(15.0, connect=5.0),
            headers={"Accept": "application/json", "User-Agent": "talent-market-scout/0.1"},
        )
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return json.dumps(
            {"error": "Job source request failed", "detail": str(exc)[:300]},
            ensure_ascii=False,
        )

    terms = [term.lower() for term in re.findall(r"[a-z0-9+#.]+", f"{query} {location}") if len(term) > 2]
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        return json.dumps(
            {"error": "Job source returned an unexpected response shape"},
            ensure_ascii=False,
        )
    matches = []
    for raw in payload["data"]:
        if not isinstance(raw, dict):
            continue
        job = normalize_job(raw)
        searchable = f"{job['title']} {job['location']} {' '.join(job['tags'])}".lower()
        if not query.strip() or any(term in searchable for term in terms):
            matches.append(job)
    return json.dumps(
        {
            "source": "Arbeitnow public job board API",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "page": page,
            "jobs": matches,
        },
        ensure_ascii=False,
    )