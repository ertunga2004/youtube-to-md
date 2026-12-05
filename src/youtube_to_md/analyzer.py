"""Multimodal video analysis and cross-video synthesis via Gemini Interactions API."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

from youtube_to_md.cache import LocalCache
from youtube_to_md.transcript import TranscriptSegment, VideoData


@dataclass(frozen=True)
class KeyframeHint:
    """A visually important moment suggested for screenshot extraction."""

    timestamp_seconds: float
    caption: str


@dataclass(frozen=True)
class AnalysisResult:
    """Structured multimodal analysis returned for a single video."""

    markdown_body: str
    keyframes: list[KeyframeHint] = field(default_factory=list)
    model_used: str = ""


def _format_ts(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _build_transcript_context(segments: list[TranscriptSegment], max_chars: int = 24000) -> str:
    """Format timestamped transcript lines within a safe prompt budget."""
    lines: list[str] = []
    used = 0
    for seg in segments:
        line = f"[{_format_ts(seg.start_seconds)}] {seg.text}"
        if used + len(line) + 1 > max_chars:
            lines.append("... (transcript truncated for context budget)")
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)


def _parse_keyframes_block(raw_text: str) -> tuple[str, list[KeyframeHint]]:
    """Extract optional ```json keyframes``` block from model markdown output."""
    pattern = re.compile(
        r"```json\s*(\{\s*\"keyframes\".*?\})\s*```",
        flags=re.DOTALL,
    )
    match = pattern.search(raw_text)
    if not match:
        return raw_text.strip(), []

    cleaned_md = (raw_text[: match.start()] + raw_text[match.end() :]).strip()
    try:
        payload = json.loads(match.group(1))
        raw_frames = payload.get("keyframes") or []
    except (json.JSONDecodeError, AttributeError):
        return cleaned_md, []

    hints: list[KeyframeHint] = []
    for item in raw_frames:
        if not isinstance(item, dict):
            continue
        ts = float(item.get("timestamp_seconds") or 0.0)
        cap = str(item.get("caption") or "").strip() or f"Frame at {_format_ts(ts)}"
        hints.append(KeyframeHint(timestamp_seconds=max(0.0, ts), caption=cap))
    return cleaned_md, hints


def is_gemini_available() -> bool:
    """Return True if GEMINI_API_KEY is set and google-genai can be imported."""
    if not os.environ.get("GEMINI_API_KEY"):
        return False
    try:
        import google.genai  # noqa: F401
        return True
    except ImportError:
        return False


def analyze_video_with_gemini(
    video: VideoData,
    mode: str = "knowledge",
    model: str = "gemini-4-hydrogen",
    cache: LocalCache | None = None,
) -> AnalysisResult | None:
    """Analyze a video with Gemini Interactions API, grounded on its transcript."""
    if not is_gemini_available():
        return None

    cache_key = f"analysis_{mode}_{model}"
    if cache is not None:
        cached = cache.get_json(video.video_id, cache_key)
        if cached and cached.get("markdown_body"):
            hints = [
                KeyframeHint(
                    timestamp_seconds=float(k.get("timestamp_seconds", 0.0)),
                    caption=str(k.get("caption", "")),
                )
                for k in cached.get("keyframes", [])
            ]
            return AnalysisResult(
                markdown_body=str(cached["markdown_body"]),
                keyframes=hints,
                model_used=str(cached.get("model_used", model)),
            )

    from google import genai

    transcript_ctx = _build_transcript_context(video.segments)
    if mode == "visual-code":
        task_instruction = (
            "Produce a comprehensive technical Markdown analysis of this video. "
            "Include: 1) Core concepts & architecture, 2) Exact code blocks or terminal commands "
            "shown on screen (in fenced code blocks), 3) Diagrams or workflows converted into "
            "valid Mermaid (`mermaid`) blocks, 4) Slide/visual takeaways with [MM:SS] timestamps."
        )
    else:
        task_instruction = (
            "Produce a structured Markdown knowledge note of this video in the video's primary "
            "language (or Turkish/English matching the transcript). Include: 1) Executive Summary, "
            "2) Key Concepts & Arguments with [MM:SS] timestamps, 3) Notable Visuals/Examples shown "
            "on screen, 4) Actionable Takeaways."
        )

    prompt = (
        f"{task_instruction}\n\n"
        "Also append at the very end a single JSON code block listing up to 5 visually "
        "important timestamps (slides, code, diagrams) for frame extraction in this exact format:\n"
        '```json\n{"keyframes": [{"timestamp_seconds": 65, "caption": "Short description"}]}\n```\n\n'
        f"Video Title: {video.title}\n"
        f"Channel: {video.channel}\n\n"
        "Grounded Timestamped Transcript:\n"
        f"{transcript_ctx}"
    )

    client = genai.Client()
    interaction = client.interactions.create(
        model=model,
        input=[
            {"type": "text", "text": prompt},
            {"type": "video", "uri": video.canonical_url},
        ],
    )
    raw_output = (getattr(interaction, "output_text", None) or "").strip()
    if not raw_output:
        return None

    md_body, keyframes = _parse_keyframes_block(raw_output)
    result = AnalysisResult(markdown_body=md_body, keyframes=keyframes, model_used=model)

    if cache is not None:
        cache.set_json(video.video_id, cache_key, result)

    return result


def synthesize_videos_with_gemini(
    videos: list[VideoData],
    analyses: dict[str, AnalysisResult],
    model: str = "gemini-4-hydrogen",
) -> str | None:
    """Produce a semantic cross-video synthesis using Gemini when 2+ videos succeeded."""
    if len(videos) < 2 or not is_gemini_available():
        return None

    from google import genai

    summaries: list[str] = []
    for v in videos[:10]:
        body = analyses[v.video_id].markdown_body if v.video_id in analyses else _build_transcript_context(v.segments, max_chars=4000)
        summaries.append(f"### Video: {v.title} ({v.video_id}) - {v.canonical_url}\n{body[:4000]}")

    prompt = (
        "Synthesize the following YouTube videos into a unified Markdown knowledge report. "
        "Include: 1) Shared Themes & Agreements (citing video IDs and [MM:SS] timestamps), "
        "2) Complementary or Contrasting Approaches, 3) Recommended Learning Path / Takeaways.\n\n"
        + "\n\n".join(summaries)
    )

    client = genai.Client()
    interaction = client.interactions.create(
        model=model,
        input=[{"type": "text", "text": prompt}],
    )
    text = (getattr(interaction, "output_text", None) or "").strip()
    return text or None
