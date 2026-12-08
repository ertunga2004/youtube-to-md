"""Multimodal video analysis and cross-video synthesis (OpenCode NVIDIA NIM & Gemini)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from youtube_to_md.cache import LocalCache
from youtube_to_md.metadata import _find_yt_dlp_cmd
from youtube_to_md.opencode_runner import (
    DEFAULT_SYNTH_MODEL,
    DEFAULT_VLM_MODEL,
    is_opencode_available,
    run_opencode_prompt,
)
from youtube_to_md.transcript import TranscriptSegment, VideoData

if TYPE_CHECKING:
    from youtube_to_md.frames import ExtractedFrame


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
    semantic_tags: list[str] = field(default_factory=list)


def _format_ts(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def parse_timestamp_str(value: Any) -> float:
    """Convert 'MM:SS', 'HH:MM:SS', or numeric seconds into float seconds."""
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    text = str(value or "").strip().strip("[]()")
    if not text:
        return 0.0
    if ":" in text:
        parts = text.split(":")
        try:
            nums = [float(p.strip()) for p in parts]
        except ValueError:
            return 0.0
        if len(nums) == 2:
            return max(0.0, nums[0] * 60.0 + nums[1])
        if len(nums) == 3:
            return max(0.0, nums[0] * 3600.0 + nums[1] * 60.0 + nums[2])
        return 0.0
    try:
        return max(0.0, float(text))
    except ValueError:
        return 0.0


def detect_primary_language(video: VideoData, explicit_lang: str | None = None) -> str:
    """Detect whether the video is Turkish ('tr') or English ('en'), honoring explicit_lang."""
    if explicit_lang and explicit_lang.strip():
        return explicit_lang.strip().lower()
    sample_parts = [video.title] + [seg.text for seg in video.segments[:15]]
    sample_text = " ".join(sample_parts)
    if any(ch in sample_text for ch in "çğıöşüÇĞİÖŞÜ"):
        return "tr"
    lowered = sample_text.casefold()
    tr_markers = (" ve ", " bir ", " için ", " nasıl ", " ile ", " bu ", " yani ")
    if sum(1 for m in tr_markers if m in lowered) >= 2:
        return "tr"
    return "en"


def _slug_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "model"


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


def _build_chapters_context(video: VideoData) -> str:
    if not video.chapters:
        return "No explicit YouTube chapters provided."
    return "\n".join(
        f"- [{_format_ts(ch.start_seconds)}] {ch.title}" for ch in video.chapters
    )


def _parse_analysis_tail_json(
    raw_text: str,
) -> tuple[str, list[KeyframeHint], list[str]]:
    """Extract trailing ```json``` metadata block containing keyframes and/or tags."""
    pattern = re.compile(r"```json\s*(\{.*?\})\s*```", flags=re.DOTALL)
    matches = list(pattern.finditer(raw_text))
    target_match = None
    payload: dict[str, Any] | None = None

    for m in reversed(matches):
        try:
            parsed = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and ("keyframes" in parsed or "tags" in parsed):
            target_match = m
            payload = parsed
            break

    if target_match is None or payload is None:
        return raw_text.strip(), [], []

    cleaned_md = (
        raw_text[: target_match.start()] + raw_text[target_match.end() :]
    ).strip()

    hints: list[KeyframeHint] = []
    for item in payload.get("keyframes") or []:
        if not isinstance(item, dict):
            continue
        if "timestamp" in item:
            ts = parse_timestamp_str(item.get("timestamp"))
        else:
            ts = parse_timestamp_str(item.get("timestamp_seconds"))
        cap = str(item.get("caption") or "").strip() or f"Frame at {_format_ts(ts)}"
        hints.append(KeyframeHint(timestamp_seconds=max(0.0, ts), caption=cap))

    tags: list[str] = []
    for raw_tag in payload.get("tags") or []:
        cleaned_tag = str(raw_tag or "").strip().lower().lstrip("#")
        if cleaned_tag and cleaned_tag not in tags:
            tags.append(cleaned_tag)

    return cleaned_md, hints, tags


def _parse_keyframes_block(raw_text: str) -> tuple[str, list[KeyframeHint]]:
    """Backward-compatible wrapper returning (cleaned_markdown, keyframes)."""
    cleaned_md, hints, _tags = _parse_analysis_tail_json(raw_text)
    return cleaned_md, hints


def _language_rule(lang: str) -> str:
    if lang.startswith("tr"):
        return (
            "Write 100% of section headings, narrative prose, explanations, and image captions "
            "in natural Turkish, while keeping exact code blocks, CLI commands, flags, and technical "
            "identifiers verbatim."
        )
    return (
        f"Write all narrative prose, section headings, and descriptions in '{lang}', "
        "keeping exact code blocks, CLI commands, and identifiers verbatim."
    )


def analyze_video_with_opencode(
    video: VideoData,
    frames: "list[ExtractedFrame]",
    out_dir: Path,
    mode: str = "knowledge",
    vlm_model: str = DEFAULT_VLM_MODEL,
    synth_model: str = DEFAULT_SYNTH_MODEL,
    cache: LocalCache | None = None,
    output_language: str | None = None,
) -> AnalysisResult | None:
    """Two-stage OpenCode NVIDIA NIM analysis: VLM frame reading + Ultra full-timeline synthesis."""
    if not is_opencode_available():
        return None

    lang = detect_primary_language(video, output_language)
    cache_key = (
        f"opencode_{mode}_{_slug_key(vlm_model)}_{_slug_key(synth_model)}_{lang}_f{len(frames)}"
    )
    if cache is not None:
        cached = cache.get_json(video.video_id, cache_key)
        if cached and cached.get("markdown_body"):
            return AnalysisResult(
                markdown_body=str(cached["markdown_body"]),
                keyframes=[],
                model_used=str(cached.get("model_used", synth_model)),
                semantic_tags=[str(t) for t in cached.get("semantic_tags", [])],
            )

    out_dir_resolved = out_dir.resolve()
    visual_notes: list[str] = []

    if frames:
        batch_size = 4
        for batch_idx in range(0, len(frames), batch_size):
            batch = frames[batch_idx : batch_idx + batch_size]
            batch_cache_key = f"vlm_batch_{_slug_key(vlm_model)}_{lang}_{batch_idx}_{len(batch)}"
            cached_batch = cache.get_json(video.video_id, batch_cache_key) if cache else None
            if cached_batch and cached_batch.get("text"):
                visual_notes.append(str(cached_batch["text"]))
                continue

            frame_lines = "\n".join(
                f"{idx + 1}. File `{f.relative_path}` | Timestamp [{_format_ts(f.timestamp_seconds)}] | Chapter/Hint: {f.caption}"
                for idx, f in enumerate(batch)
            )
            vlm_prompt = (
                "Inspect each attached screenshot in order and extract concrete technical information.\n"
                f"{_language_rule(lang)}\n"
                "For EVERY attached image, output one concise bullet block starting with its exact file path:\n"
                "- `<relative_path>` ([MM:SS]) | STATUS: INFORMATIVE or SKIP\n"
                "  - Mark STATUS: SKIP if the frame is a black transition mask, wipe animation, or pure talking-head with no slide/diagram/UI/code.\n"
                "  - If INFORMATIVE, transcribe visible slide titles, diagrams/arrows, exact code/CLI commands, UI labels, and metrics.\n\n"
                f"Video Title: {video.title}\n"
                f"Attached frames:\n{frame_lines}"
            )
            batch_files = [out_dir_resolved / f.relative_path for f in batch]
            batch_text = run_opencode_prompt(
                prompt=vlm_prompt,
                model=vlm_model,
                cwd=out_dir_resolved,
                files=batch_files,
                timeout=180,
            )
            visual_notes.append(batch_text)
            if cache is not None:
                cache.set_json(video.video_id, batch_cache_key, {"text": batch_text})

    visual_section = (
        "\n\n".join(visual_notes)
        if visual_notes
        else "No screenshot frames were extracted for this run."
    )
    frame_catalog = (
        "\n".join(
            f"- `![{_format_ts(f.timestamp_seconds)} - <Kısa Açıklama>]({f.relative_path})`"
            for f in frames
        )
        if frames
        else "None"
    )
    transcript_ctx = _build_transcript_context(video.segments, max_chars=80000)
    chapters_ctx = _build_chapters_context(video)
    lang_rule = _language_rule(lang)

    if mode == "visual-code":
        mode_goal = (
            "Produce a publication-grade, comprehensive technical Markdown note covering the ENTIRE video "
            "from start to finish (all chapters and all methods/sections, including the final third of the video)."
        )
    else:
        mode_goal = (
            "Produce a publication-grade structured knowledge note covering the ENTIRE video from start to finish "
            "(executive summary, every major concept/argument with [MM:SS] timestamps, visual takeaways, and actionable steps)."
        )

    synth_prompt = (
        f"{mode_goal}\n"
        f"{lang_rule}\n\n"
        "Formatting & Quality Rules:\n"
        "1. Start directly with `### 1. ...` numbered subsections (do NOT repeat the video title as H1/H2).\n"
        "2. Cover EVERY chapter/major section across the whole timeline; never truncate or skip the ending.\n"
        "3. Embed informative frames INLINE directly inside the exact section where that slide/UI/diagram is discussed "
        "using `![MM:SS - Açıklama](assets/...)`. Omit frames marked `STATUS: SKIP`.\n"
        "4. Put real shell/CLI commands or code in ```bash / ```python blocks, and natural-language chat prompts in ```text blocks "
        "(never put conversational sentences inside ```bash).\n"
        "5. Reconstruct key architectures/workflows into valid ```mermaid blocks (quote labels with parentheses/special chars, e.g. `A[\"Label (Info)\"]`).\n"
        "6. End with a single JSON code block listing 5–7 domain-specific tags (no filler words like 'yani', 'sekilde', 'bak'):\n"
        '```json\n{"tags": ["concept-1", "concept-2", "concept-3", "concept-4", "concept-5"]}\n```\n\n'
        f"Video Title: {video.title}\n"
        f"Channel: {video.channel}\n"
        f"Duration: {_format_ts(video.duration_seconds) if video.duration_seconds > 0 else 'Unknown'}\n\n"
        f"Chapters:\n{chapters_ctx}\n\n"
        f"Available Frame Markdown Links:\n{frame_catalog}\n\n"
        f"Visual Frame Inspection Notes:\n{visual_section}\n\n"
        f"Full Timestamped Transcript:\n{transcript_ctx}"
    )

    used_synth = synth_model
    try:
        raw_output = run_opencode_prompt(
            prompt=synth_prompt,
            model=used_synth,
            cwd=out_dir_resolved,
            timeout=300,
        )
    except Exception:
        if used_synth == vlm_model:
            raise
        used_synth = vlm_model
        raw_output = run_opencode_prompt(
            prompt=synth_prompt,
            model=used_synth,
            cwd=out_dir_resolved,
            timeout=300,
        )

    md_body, _hints, tags = _parse_analysis_tail_json(raw_output)
    model_label = f"{vlm_model} + {used_synth}" if frames else used_synth
    result = AnalysisResult(
        markdown_body=md_body,
        keyframes=[],
        model_used=model_label,
        semantic_tags=tags,
    )
    if cache is not None:
        cache.set_json(video.video_id, cache_key, result)
    return result


def synthesize_videos_with_opencode(
    videos: list[VideoData],
    analyses: dict[str, AnalysisResult],
    out_dir: Path,
    synth_model: str = DEFAULT_SYNTH_MODEL,
    output_language: str | None = None,
) -> str | None:
    """Produce a semantic cross-video synthesis via OpenCode NVIDIA NIM."""
    if len(videos) < 2 or not is_opencode_available():
        return None

    lang = output_language or detect_primary_language(videos[0])
    lang_rule = _language_rule(lang)
    cwd_resolved = out_dir.resolve()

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
        scope = f"Batch {batch_idx} of " if batch_idx is not None else ""
        prompt = (
            f"Synthesize this {scope}YouTube video group into a unified Markdown knowledge report. "
            f"{lang_rule} "
            "Include: 1) Shared Themes & Agreements (citing video IDs and [MM:SS] timestamps), "
            "2) Complementary or Contrasting Approaches, 3) Recommended Learning Path / Takeaways.\n\n"
            + "\n\n".join(summaries)
        )
        return run_opencode_prompt(prompt=prompt, model=synth_model, cwd=cwd_resolved, timeout=300)

    if len(videos) <= 10:
        return _summarize_batch(videos) or None

    mapped: list[str] = []
    for idx in range(0, len(videos), 8):
        part = _summarize_batch(videos[idx : idx + 8], batch_idx=(idx // 8) + 1)
        if part:
            mapped.append(part)
    if not mapped:
        return None

    reduce_prompt = (
        f"Perform the final Reduce synthesis across {len(videos)} YouTube videos "
        f"({len(mapped)} batch reports). {lang_rule} "
        "Preserve key video IDs and [MM:SS] timestamps, highlighting overarching themes, contrasts, "
        "and a unified learning roadmap.\n\n"
        + "\n\n---\n\n".join(mapped)
    )
    return run_opencode_prompt(prompt=reduce_prompt, model=synth_model, cwd=cwd_resolved, timeout=300) or None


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

    lang = detect_primary_language(video, output_language)
    cache_key = f"analysis_{mode}_{model}_{lang}"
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
                semantic_tags=[str(t) for t in cached.get("semantic_tags", [])],
            )

    from google import genai

    lang_rule = _language_rule(lang)
    transcript_ctx = _build_transcript_context(video.segments)
    chapters_ctx = _build_chapters_context(video)

    if mode == "visual-code":
        task_instruction = (
            "Produce a comprehensive technical Markdown analysis covering the ENTIRE video from start to finish. "
            f"{lang_rule} "
            "Start directly with ### numbered subsections without repeating the video title as H1/H2. "
            "Include: 1) Core concepts & architecture, 2) Exact code blocks or terminal commands "
            "shown on screen (and keep natural-language prompts in ```text blocks), 3) Diagrams or workflows converted into "
            "valid Mermaid (`mermaid`) blocks, 4) Slide/visual takeaways with [MM:SS] timestamps."
        )
    else:
        task_instruction = (
            "Produce a structured Markdown knowledge note covering the ENTIRE video from start to finish. "
            f"{lang_rule} "
            "Start directly with ### numbered subsections without repeating the video title as H1/H2. "
            "Include: 1) Executive Summary, "
            "2) Key Concepts & Arguments with [MM:SS] timestamps, 3) Notable Visuals/Examples shown "
            "on screen, 4) Actionable Takeaways."
        )

    prompt = (
        f"{task_instruction}\n\n"
        "Also append at the very end a single JSON code block listing up to 10 visually "
        "important timestamps (using exact \"MM:SS\" strings, NOT integer math) and 5–7 domain tags:\n"
        '```json\n{"keyframes": [{"timestamp": "01:05", "caption": "Short description"}], "tags": ["concept-1", "concept-2"]}\n```\n\n'
        f"Video Title: {video.title}\n"
        f"Channel: {video.channel}\n\n"
        f"Chapters:\n{chapters_ctx}\n\n"
        "Grounded Timestamped Transcript:\n"
        f"{transcript_ctx}"
    )

    client = genai.Client()
    used_model = model
    raw_output = ""
    last_exc: Exception | None = None

    for attempt, wait_s in enumerate((0, 2, 5)):
        if wait_s:
            time.sleep(wait_s)
        try:
            interaction = client.interactions.create(
                model=used_model,
                input=[
                    {"type": "text", "text": prompt},
                    {"type": "video", "uri": video.canonical_url},
                ],
            )
            raw_output = (getattr(interaction, "output_text", None) or "").strip()
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            err_lower = str(exc).lower()
            is_503 = "503" in err_lower or "service_unavailable" in err_lower or "high demand" in err_lower
            if is_503 and attempt < 2:
                continue
            if is_503:
                used_model = "gemini-4-neon" if model != "gemini-4-neon" else "gemini-4-hydrogen"
                interaction = client.interactions.create(
                    model=used_model,
                    input=[
                        {"type": "text", "text": prompt},
                        {"type": "video", "uri": video.canonical_url},
                    ],
                )
                raw_output = (getattr(interaction, "output_text", None) or "").strip()
                last_exc = None
                break
            if download_fallback:
                raw_output = _analyze_via_file_upload(client, video, prompt, used_model)
                last_exc = None
                break
            raise

    if last_exc is not None:
        raise last_exc
    if not raw_output:
        return None

    md_body, keyframes, tags = _parse_analysis_tail_json(raw_output)
    result = AnalysisResult(
        markdown_body=md_body,
        keyframes=keyframes,
        model_used=used_model,
        semantic_tags=tags,
    )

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
