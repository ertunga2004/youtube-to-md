"""Local JSON cache for video metadata, transcripts, and LLM analysis."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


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
        """Persist a dict or dataclass payload as UTF-8 JSON."""
        if not self.enabled:
            return None
        path = self._path(video_id, kind)
        path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(payload, ensure_ascii=False, indent=2, default=_default_serializer)
        path.write_text(serialized, encoding="utf-8")
        return path
