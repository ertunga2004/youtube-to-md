"""YouTube URL / local media parsing, timecode parsing, and URL-file loading."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlparse

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")

LOCAL_VIDEO_EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov"}
LOCAL_AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a"}
LOCAL_MEDIA_EXTENSIONS = LOCAL_VIDEO_EXTENSIONS | LOCAL_AUDIO_EXTENSIONS


@dataclass(frozen=True)
class VideoTarget:
    """Normalized YouTube or local media target."""

    raw_input: str
    video_id: str
    canonical_url: str
    is_local: bool = False
    local_path: Path | None = None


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


def _looks_like_local_media_input(text: str) -> bool:
    """Return True if input looks like a local filesystem path with a supported media extension."""
    if text.lower().startswith(("http://", "https://")):
        return False
    candidate = Path(text)
    if candidate.suffix.lower() in LOCAL_MEDIA_EXTENSIONS:
        return True
    return False


def parse_video_target(raw: str) -> VideoTarget:
    """Parse a raw YouTube URL/ID or local media file path into a normalized VideoTarget."""
    text = raw.strip()
    if not text:
        raise ValueError("Empty YouTube URL, video ID, or local media path.")

    if _looks_like_local_media_input(text):
        resolved = Path(text).expanduser().resolve()
        if not resolved.is_file():
            raise ValueError(f"Local media file not found: {raw!r}")
        digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:10]
        return VideoTarget(
            raw_input=text,
            video_id=f"local_{digest}",
            canonical_url=resolved.as_uri(),
            is_local=True,
            local_path=resolved,
        )

    video_id = extract_video_id(text)
    return VideoTarget(
        raw_input=text,
        video_id=video_id,
        canonical_url=f"https://www.youtube.com/watch?v={video_id}",
    )


def parse_timecode(value: str | float | int) -> float:
    """Parse '90', '90.5', '01:30', or '01:02:03.5' into non-negative float seconds."""
    if isinstance(value, bool):
        raise ValueError(f"Invalid timecode: {value!r}")

    if isinstance(value, (int, float)):
        num = float(value)
        if not math.isfinite(num) or num < 0.0:
            raise ValueError(f"Timecode must be non-negative and finite: {value!r}")
        return num

    if not isinstance(value, str):
        raise ValueError(f"Invalid timecode type: {type(value).__name__}")

    text = value.strip()
    if not text:
        raise ValueError("Empty timecode.")

    if ":" not in text:
        try:
            num = float(text)
        except ValueError as exc:
            raise ValueError(f"Invalid numeric timecode: {value!r}") from exc
        if not math.isfinite(num) or num < 0.0:
            raise ValueError(f"Timecode must be non-negative and finite: {value!r}")
        return num

    parts = text.split(":")
    if len(parts) not in (2, 3) or any(not p.strip() or p.strip().startswith("-") for p in parts):
        raise ValueError(f"Invalid MM:SS or HH:MM:SS timecode: {value!r}")

    try:
        secs = float(parts[-1])
        mins = int(parts[-2])
        hours = int(parts[0]) if len(parts) == 3 else 0
    except ValueError as exc:
        raise ValueError(f"Invalid timecode components: {value!r}") from exc

    if not math.isfinite(secs) or secs < 0.0 or secs >= 60.0 or mins < 0 or hours < 0:
        raise ValueError(f"Timecode values out of range: {value!r}")
    if len(parts) == 3 and mins >= 60:
        raise ValueError(f"Minutes must be < 60 in HH:MM:SS timecode: {value!r}")

    return float(hours * 3600 + mins * 60) + secs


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
