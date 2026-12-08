"""Local JSON cache and archive tracking for video metadata, transcripts, and LLM analysis."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

_CACHE_LOCK = threading.Lock()
_ARCHIVE_LOCK = threading.Lock()


def compute_fingerprint(*parts: str) -> str:
    """Return a deterministic 12-character SHA-256 hex fingerprint for cache keys."""
    joined = "\n".join(str(p) for p in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:12]


def _default_serializer(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


class LocalCache:
    """File-based JSON cache keyed by video ID and artifact kind."""

    def __init__(self, cache_dir: Path, enabled: bool = True) -> None:
        self.cache_dir = cache_dir
        self.enabled = enabled

    def _path(self, video_id: str, kind: str) -> Path:
        return self.cache_dir / video_id / f"{kind}.json"

    def get_json(self, video_id: str, kind: str) -> dict[str, Any] | None:
        """Return cached JSON dict if enabled and present, else None."""
        if not self.enabled:
            return None
        path = self._path(video_id, kind)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def set_json(self, video_id: str, kind: str, payload: Any) -> Path | None:
        """Persist a dict or dataclass payload atomically as UTF-8 JSON."""
        if not self.enabled:
            return None
        path = self._path(video_id, kind)
        serialized = json.dumps(payload, ensure_ascii=False, indent=2, default=_default_serializer)
        tmp_name = f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp_path = path.with_name(tmp_name)
        with _CACHE_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                tmp_path.write_text(serialized, encoding="utf-8")
                tmp_path.replace(path)
            except BaseException:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                raise
        return path


def load_archive_ids(archive_path: Path) -> set[str]:
    """Load processed video IDs from an archive file (one ID per non-empty, non-# line)."""
    if not archive_path.is_file():
        return set()
    ids: set[str] = set()
    for raw_line in archive_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        ids.add(line)
    return ids


def append_archive_id(archive_path: Path, video_id: str) -> None:
    """Thread-safely append a video ID to the archive file if not already present."""
    cleaned = video_id.strip()
    if not cleaned:
        return
    with _ARCHIVE_LOCK:
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        existing = load_archive_ids(archive_path)
        if cleaned in existing:
            return
        with archive_path.open("a", encoding="utf-8") as fh:
            fh.write(f"{cleaned}\n")
