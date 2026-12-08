"""YouTube URL parsing, normalization, and URL-file loading."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlparse

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


@dataclass(frozen=True)
class VideoTarget:
    """Normalized YouTube video target."""

    raw_input: str
    video_id: str
    canonical_url: str


def extract_video_id(raw: str) -> str:
    """Extract an 11-character YouTube video ID from a URL or raw ID."""
    text = raw.strip()
    if not text:
        raise ValueError("Empty YouTube URL or video ID.")

    if _VIDEO_ID_RE.match(text):
        return text

    parsed = urlparse(text)
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]

    if host == "youtu.be":
        candidate = parsed.path.lstrip("/").split("/")[0]
        if _VIDEO_ID_RE.match(candidate):
            return candidate

    if host in {"youtube.com", "m.youtube.com", "music.youtube.com"}:
        if parsed.path == "/watch":
            v_vals = parse_qs(parsed.query).get("v", [])
            if v_vals and _VIDEO_ID_RE.match(v_vals[0]):
                return v_vals[0]
        for prefix in ("/shorts/", "/embed/", "/live/"):
            if parsed.path.startswith(prefix):
                candidate = parsed.path[len(prefix) :].split("/")[0]
                if _VIDEO_ID_RE.match(candidate):
                    return candidate

    raise ValueError(f"Unsupported or invalid YouTube URL: {raw!r}")


def is_playlist_url(raw: str) -> bool:
    """Return True if the input URL points to a YouTube playlist."""
    text = raw.strip()
    if not text or _VIDEO_ID_RE.match(text):
        return False
    parsed = urlparse(text)
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    if host not in {"youtube.com", "m.youtube.com", "music.youtube.com"}:
        return False
    query = parse_qs(parsed.query)
    if parsed.path == "/playlist" and "list" in query:
        return True
    if parsed.path == "/watch" and "list" in query and "v" not in query:
        return True
    return False


def extract_playlist_url(raw: str) -> str | None:
    """Return canonical playlist URL if a `list=` query parameter is present, else None."""
    text = raw.strip()
    if not text or _VIDEO_ID_RE.match(text):
        return None
    parsed = urlparse(text)
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    if host not in {"youtube.com", "m.youtube.com", "music.youtube.com"}:
        return None
    list_vals = parse_qs(parsed.query).get("list", [])
    if list_vals and list_vals[0].strip():
        return f"https://www.youtube.com/playlist?list={list_vals[0].strip()}"
    return None


def parse_video_target(raw: str) -> VideoTarget:
    """Parse a raw URL or video ID into a canonical VideoTarget."""
    video_id = extract_video_id(raw)
    return VideoTarget(
        raw_input=raw.strip(),
        video_id=video_id,
        canonical_url=f"https://www.youtube.com/watch?v={video_id}",
    )


def load_urls_from_file(path: Path) -> list[str]:
    """Load non-empty, non-comment lines from a UTF-8 URL file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    urls: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        urls.append(stripped)
    return urls
