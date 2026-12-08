"""Multimodal video analysis and cross-video synthesis via Gemini Interactions API."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from youtube_to_md.cache import LocalCache
from youtube_to_md.metadata import _find_yt_dlp_cmd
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


def _build_transcript_context(segments: list[TranscriptSegment], max_chars: int = 80000) -> str:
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


def _analyze_via_file_upload(
    client: Any,
    video: VideoData,
    prompt: str,
    model: str,
) -> str:
    """Download video temporarily and upload via Gemini Files API for non-public fallback."""
    cmd_prefix = _find_yt_dlp_cmd()
    if cmd_prefix is None:
        raise RuntimeError("yt-dlp is required for --download-fallback.")

    with tempfile.TemporaryDirectory(prefix="yt2md_fb_") as tmp:
        tmp_path = Path(tmp)
        dl_cmd = [
            *cmd_prefix,
            "-f",
            "best[height<=720][ext=mp4]/best[height<=720]/best",
            "--no-playlist",
            "--no-warnings",
            "-o",
            str(tmp_path / "%(id)s.%(ext)s"),
            video.canonical_url,
        ]
        proc = subprocess.run(dl_cmd, capture_output=True, text=True, timeout=300, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Video download fallback failed: {proc.stderr.strip()}")
        files = [p for p in tmp_path.iterdir() if p.is_file()]
        if not files:
            raise RuntimeError("No video file produced by yt-dlp.")

        uploaded = client.files.upload(file=str(files[0]))
        while not uploaded.state or uploaded.state.name != "ACTIVE":
            if uploaded.state and uploaded.state.name == "FAILED":
                raise RuntimeError("Gemini Files API video processing failed.")
            time.sleep(5)
            uploaded = client.files.get(name=uploaded.name)

        interaction = client.interactions.create(
            model=model,
            input=[
                {"type": "text", "text": prompt},
                {"type": "video", "uri": uploaded.uri, "mime_type": uploaded.mime_type},
            ],
        )
        return (getattr(interaction, "output_text", None) or "").strip()


def analyze_video_with_gemini(
    video: VideoData,
    mode: str = "knowledge",
    model: str = "gemini-4-hydrogen",
    cache: LocalCache | None = None,
    download_fallback: bool = False,
    output_language: str | None = None,
) -> AnalysisResult | None:
    """Analyze a video with Gemini Interactions API, grounded on its transcript."""
    if not is_gemini_available():
        return None

    lang_suffix = f"_{output_language}" if output_language else ""
    cache_key = f"analysis_{mode}_{model}{lang_suffix}"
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

    lang_rule = (
        f"Write all narrative prose, section headings, and descriptions in '{output_language}' "
        "(keeping exact code blocks, CLI commands, and identifiers verbatim)."
        if output_language
        else "Write all narrative prose, section headings, and descriptions in the video's "
        "primary spoken language (matching the transcript, e.g. Turkish if the video is Turkish), "
        "keeping exact code blocks, CLI commands, and identifiers verbatim."
    )

    transcript_ctx = _build_transcript_context(video.segments)
    if mode == "visual-code":
        task_instruction = (
            "Produce a comprehensive technical Markdown analysis of this video. "
            f"{lang_rule} "
            "Start directly with ### numbered subsections without repeating the video title as H1/H2. "
            "Include: 1) Core concepts & architecture, 2) Exact code blocks or terminal commands "
            "shown on screen (in fenced code blocks), 3) Diagrams or workflows converted into "
            "valid Mermaid (`mermaid`) blocks, 4) Slide/visual takeaways with [MM:SS] timestamps."
        )
    else:
        task_instruction = (
            "Produce a structured Markdown knowledge note of this video. "
            f"{lang_rule} "
            "Start directly with ### numbered subsections without repeating the video title as H1/H2. "
            "Include: 1) Executive Summary, "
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
    used_model = model
    try:
        interaction = client.interactions.create(
            model=used_model,
            input=[
                {"type": "text", "text": prompt},
                {"type": "video", "uri": video.canonical_url},
            ],
        )
        raw_output = (getattr(interaction, "output_text", None) or "").strip()
    except Exception as exc:
        err_lower = str(exc).lower()
        if "503" in err_lower or "service_unavailable" in err_lower or "high demand" in err_lower:
            fallback_model = "gemini-3.5-flash-lite" if model != "gemini-3.5-flash-lite" else "gemini-4-neon"
            used_model = fallback_model
            interaction = client.interactions.create(
                model=used_model,
                input=[
                    {"type": "text", "text": prompt},
                    {"type": "video", "uri": video.canonical_url},
                ],
            )
            raw_output = (getattr(interaction, "output_text", None) or "").strip()
        elif download_fallback:
            raw_output = _analyze_via_file_upload(client, video, prompt, model)
        else:
            raise

    if not raw_output:
        return None

    md_body, keyframes = _parse_keyframes_block(raw_output)
    result = AnalysisResult(markdown_body=md_body, keyframes=keyframes, model_used=used_model)

    if cache is not None:
        cache.set_json(video.video_id, cache_key, result)

    return result


def synthesize_videos_with_gemini(
    videos: list[VideoData],
    analyses: dict[str, AnalysisResult],
    model: str = "gemini-4-hydrogen",
    output_language: str | None = None,
) -> str | None:
    """Produce a semantic cross-video synthesis (direct for <=10 videos, Map-Reduce for 10+)."""
    if len(videos) < 2 or not is_gemini_available():
        return None

    from google import genai

    client = genai.Client()

    def _summarize_batch(batch: list[VideoData], batch_idx: int | None = None) -> str:
        summaries: list[str] = []
        for v in batch:
            body = (
                analyses[v.video_id].markdown_body
                if v.video_id in analyses
                else _build_transcript_context(v.segments, max_chars=4000)
            )
            summaries.append(
                f"### Video: {v.title} ({v.video_id}) - {v.canonical_url}\n{body[:4000]}"
            )
        scope_label = f"Batch {batch_idx} of " if batch_idx is not None else ""
        lang_hint = (
            f" Write the synthesis in '{output_language}'."
            if output_language
            else " Match the primary language of the source videos."
        )
        prompt = (
            f"Synthesize this {scope_label}YouTube video group into a unified Markdown knowledge report.{lang_hint} "
            "Include: 1) Shared Themes & Agreements (citing video IDs and [MM:SS] timestamps), "
            "2) Complementary or Contrasting Approaches, 3) Recommended Learning Path / Takeaways.\n\n"
            + "\n\n".join(summaries)
        )
        interaction = client.interactions.create(
            model=model,
            input=[{"type": "text", "text": prompt}],
        )
        return (getattr(interaction, "output_text", None) or "").strip()

    if len(videos) <= 10:
        text = _summarize_batch(videos)
        return text or None

    # Map-Reduce for 10+ videos: map in batches of 8, then reduce into one report.
    batch_size = 8
    mapped_summaries: list[str] = []
    for idx in range(0, len(videos), batch_size):
        batch = videos[idx : idx + batch_size]
        batch_text = _summarize_batch(batch, batch_idx=(idx // batch_size) + 1)
        if batch_text:
            mapped_summaries.append(batch_text)

    if not mapped_summaries:
        return None

    reduce_prompt = (
        f"You are performing the final Reduce synthesis across {len(videos)} YouTube videos "
        f"({len(mapped_summaries)} mapped batch reports). Produce ONE cohesive Markdown knowledge report "
        "preserving key video IDs and [MM:SS] timestamps, highlighting overarching themes, contrasts, "
        "and a unified learning roadmap.\n\n"
        + "\n\n---\n\n".join(mapped_summaries)
    )
    final_interaction = client.interactions.create(
        model=model,
        input=[{"type": "text", "text": reduce_prompt}],
    )
    final_text = (getattr(final_interaction, "output_text", None) or "").strip()
    return final_text or None
