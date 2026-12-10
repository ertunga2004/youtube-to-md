"""Audio download and speech-to-text transcription (faster-whisper + Gemini fallback)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from youtube_to_md.metadata import _find_yt_dlp_cmd
from youtube_to_md.transcript import TranscriptFetchError, TranscriptSegment

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
_INCOMPLETE_DOWNLOAD_SUFFIXES = (".part", ".ytdl", ".tmp", ".temp")


def _pick_completed_media_file(directory: Path) -> Path | None:
    """Return the largest completed downloaded media file, ignoring partial temp artifacts."""
    candidates = [
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() not in _INCOMPLETE_DOWNLOAD_SUFFIXES
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_size)


@contextmanager
def gemini_uploaded_file(
    client: Any,
    file_path: Path,
    poll_interval: float = 3.0,
    timeout_seconds: float = 180.0,
) -> Iterator[Any]:
    """Upload a local media file to Gemini Files API, poll until ACTIVE with timeout, and always delete."""
    uploaded = client.files.upload(file=str(file_path))
    try:
        deadline = time.monotonic() + max(1.0, timeout_seconds)
        while not getattr(uploaded, "state", None) or uploaded.state.name != "ACTIVE":
            if getattr(uploaded, "state", None) and uploaded.state.name == "FAILED":
                raise RuntimeError("Gemini Files API media processing failed.")
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Gemini Files API media processing timed out after {timeout_seconds:.0f}s."
                )
            time.sleep(poll_interval)
            uploaded = client.files.get(name=uploaded.name)
        yield uploaded
    finally:
        file_name = getattr(uploaded, "name", None)
        if file_name:
            try:
                client.files.delete(name=file_name)
            except Exception:  # noqa: BLE001
                pass


def download_audio(canonical_url: str, target_dir: Path) -> Path:
    """Download best audio stream using yt-dlp into target_dir and return file path."""
    cmd_prefix = _find_yt_dlp_cmd()
    if cmd_prefix is None:
        raise TranscriptFetchError(
            "yt-dlp is required to download audio for Whisper transcription. "
            "Install with: pip install 'youtube-to-md[media]'"
        )

    out_template = str(target_dir / "%(id)s.%(ext)s")
    cmd = [
        *cmd_prefix,
        "-f",
        "bestaudio/best",
        "--no-playlist",
        "--no-warnings",
        "-o",
        out_template,
        canonical_url,
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise TranscriptFetchError(f"Audio download failed: {err}")

    selected = _pick_completed_media_file(target_dir)
    if selected is None:
        raise TranscriptFetchError("yt-dlp completed but no audio file was produced.")
    return selected


def _decode_audio_with_ffmpeg(audio_path: Path) -> Any:
    """Decode audio to 16kHz mono float32 numpy array via ffmpeg to avoid PyAV version issues."""
    ffmpeg_exe = shutil.which("ffmpeg")
    if not ffmpeg_exe:
        return str(audio_path)

    import numpy as np

    cmd = [
        ffmpeg_exe,
        "-nostdin",
        "-threads",
        "0",
        "-i",
        str(audio_path),
        "-f",
        "s16le",
        "-ac",
        "1",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=180, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return str(audio_path)
    return np.frombuffer(proc.stdout, np.int16).flatten().astype(np.float32) / 32768.0


def transcribe_with_faster_whisper(
    audio_path: Path,
    model_size: str = "small",
    language: str | None = None,
) -> list[TranscriptSegment]:
    """Transcribe local audio file into timestamped TranscriptSegments using faster-whisper."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise TranscriptFetchError(
            "faster-whisper is not installed. Install with: pip install 'youtube-to-md[whisper]'"
        ) from exc

    kwargs: dict[str, Any] = {"vad_filter": True}
    if language:
        kwargs["language"] = language

    audio_input = _decode_audio_with_ffmpeg(audio_path)
    try:
        model = WhisperModel(model_size, device="auto", compute_type="int8")
        raw_segments, _info = model.transcribe(audio_input, **kwargs)
        segments = _collect_whisper_segments(raw_segments)
    except RuntimeError as exc:
        if "cuda" in str(exc).lower() or "cublas" in str(exc).lower() or "cudnn" in str(exc).lower():
            model = WhisperModel(model_size, device="cpu", compute_type="int8")
            raw_segments, _info = model.transcribe(audio_input, **kwargs)
            segments = _collect_whisper_segments(raw_segments)
        else:
            raise
    if not segments:
        raise TranscriptFetchError("faster-whisper produced no speech segments.")
    return segments


def _collect_whisper_segments(raw_segments: Any) -> list[TranscriptSegment]:
    """Convert faster-whisper segment iterator into TranscriptSegment list."""
    segments: list[TranscriptSegment] = []
    for seg in raw_segments:
        text = str(seg.text).strip()
        if not text:
            continue
        start = float(seg.start)
        end = float(seg.end)
        segments.append(
            TranscriptSegment(
                start_seconds=start,
                duration_seconds=max(0.0, end - start),
                text=text,
            )
        )
    return segments


def transcribe_audio_with_gemini(
    audio_path: Path,
    model_name: str = DEFAULT_GEMINI_MODEL,
    timeout_seconds: float = 180.0,
) -> list[TranscriptSegment]:
    """Fallback: upload audio via Gemini Files API and extract timestamped transcript."""
    if not os.environ.get("GEMINI_API_KEY"):
        raise TranscriptFetchError("GEMINI_API_KEY is not set for Gemini audio transcription.")
    try:
        from google import genai
    except ImportError as exc:
        raise TranscriptFetchError(
            "google-genai is not installed. Install with: pip install 'youtube-to-md[ai]'"
        ) from exc

    client = genai.Client()
    prompt = (
        "Transcribe the entire spoken audio verbatim in its original language. "
        "Return ONLY a JSON array of objects with keys: "
        '"start_seconds" (number), "duration_seconds" (number), "text" (string).'
    )
    try:
        with gemini_uploaded_file(
            client,
            audio_path,
            poll_interval=3.0,
            timeout_seconds=timeout_seconds,
        ) as uploaded:
            interaction = client.interactions.create(
                model=model_name,
                input=[
                    {"type": "text", "text": prompt},
                    {"type": "audio", "uri": uploaded.uri, "mime_type": uploaded.mime_type},
                ],
            )
    except (TimeoutError, RuntimeError) as exc:
        raise TranscriptFetchError(f"Gemini audio transcription failed: {exc}") from exc
    raw_text = (interaction.output_text or "").strip()
    match = re.search(r"\[.*\]", raw_text, flags=re.DOTALL)
    if not match:
        raise TranscriptFetchError("Gemini audio transcription did not return valid JSON segments.")

    items = json.loads(match.group(0))
    segments = [
        TranscriptSegment(
            start_seconds=float(item.get("start_seconds", 0.0)),
            duration_seconds=float(item.get("duration_seconds", 0.0)),
            text=str(item.get("text", "")).strip(),
        )
        for item in items
        if isinstance(item, dict) and str(item.get("text", "")).strip()
    ]
    if not segments:
        raise TranscriptFetchError("Gemini audio transcription returned empty segments.")
    return segments


def fetch_audio_transcript(
    canonical_url: str,
    whisper_model: str = "small",
    language: str | None = None,
    gemini_model: str = DEFAULT_GEMINI_MODEL,
    allow_gemini_fallback: bool = False,
) -> tuple[list[TranscriptSegment], str]:
    """Download audio and transcribe via faster-whisper, falling back to Gemini only when explicitly enabled."""
    with tempfile.TemporaryDirectory(prefix="yt2md_audio_") as tmp:
        audio_path = download_audio(canonical_url, Path(tmp))
        try:
            segs = transcribe_with_faster_whisper(
                audio_path, model_size=whisper_model, language=language
            )
            return segs, f"faster-whisper:{whisper_model}"
        except TranscriptFetchError as whisper_exc:
            if allow_gemini_fallback and os.environ.get("GEMINI_API_KEY"):
                segs = transcribe_audio_with_gemini(audio_path, model_name=gemini_model)
                return segs, f"gemini-audio:{gemini_model}"
            raise whisper_exc
