"""Multimodal video analysis and cross-video synthesis (OpenCode NVIDIA NIM & Gemini)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from youtube_to_md.audio_transcribe import (
    DEFAULT_GEMINI_MODEL,
    _pick_completed_media_file,
    gemini_uploaded_file,
)
from youtube_to_md.cache import LocalCache, compute_fingerprint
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

PROMPT_VERSION = "v7.1"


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
            "in natural, grammatically clean Turkish, while keeping exact code blocks, CLI commands, "
            "flags, and technical identifiers verbatim. Never drift into foreign/non-Turkish prose "
            "words or Cyrillic/German characters (e.g., never write 'über', 'агент', or mixed-script "
            "typos; use proper Turkish equivalents like 'üzerinden' and 'ajan'), and always place a "
            "space after commas in prose."
        )
    return (
        f"Write all narrative prose, section headings, and descriptions in '{lang}', "
        "keeping exact code blocks, CLI commands, and identifiers verbatim."
    )


def _split_segments_into_chunks(
    video: VideoData,
    max_chunk_chars: int = 28000,
    overlap_seconds: float = 0.0,
) -> list[tuple[float, float, list[TranscriptSegment]]]:
    """Split transcript segments chronologically into <= max_chunk_chars chunks, aligning to chapters when >= 60% full."""
    if not video.segments:
        return []

    budget = max(1, max_chunk_chars)
    chapter_starts = sorted(
        {float(ch.start_seconds) for ch in video.chapters if float(ch.start_seconds) > 0.0}
    )
    next_ch_idx = 0

    raw_chunks: list[list[TranscriptSegment]] = []
    cur_segs: list[TranscriptSegment] = []
    cur_chars = 0

    for seg in video.segments:
        line = f"[{_format_ts(seg.start_seconds)}] {seg.text}"
        line_cost = len(line) + 1

        if not cur_segs:
            while next_ch_idx < len(chapter_starts) and chapter_starts[next_ch_idx] <= seg.start_seconds:
                next_ch_idx += 1
            cur_segs.append(seg)
            cur_chars = line_cost
            continue

        crossed_chapter = False
        while next_ch_idx < len(chapter_starts) and seg.start_seconds >= chapter_starts[next_ch_idx]:
            crossed_chapter = True
            next_ch_idx += 1

        should_split = (cur_chars + line_cost > budget) or (
            crossed_chapter and cur_chars >= int(0.6 * budget)
        )
        if should_split:
            raw_chunks.append(list(cur_segs))
            cur_segs = [seg]
            cur_chars = line_cost
        else:
            cur_segs.append(seg)
            cur_chars += line_cost

    if cur_segs:
        raw_chunks.append(list(cur_segs))

    chunks: list[tuple[float, float, list[TranscriptSegment]]] = []
    for idx, base_segs in enumerate(raw_chunks):
        chunk_segs = list(base_segs)
        if overlap_seconds > 0.0 and idx > 0 and raw_chunks[idx - 1]:
            prev_segs = raw_chunks[idx - 1]
            cutoff = prev_segs[-1].start_seconds - overlap_seconds
            tail_candidates = [s for s in prev_segs if s.start_seconds >= cutoff]
            # Guarantee forward progress: never duplicate the entire previous chunk and cap overlap budget.
            if len(tail_candidates) >= len(prev_segs):
                tail_candidates = tail_candidates[1:]
            max_overlap_chars = max(1, int(0.35 * budget))
            kept_overlap: list[TranscriptSegment] = []
            overlap_chars = 0
            for s in reversed(tail_candidates):
                scost = len(f"[{_format_ts(s.start_seconds)}] {s.text}") + 1
                if kept_overlap and overlap_chars + scost > max_overlap_chars:
                    break
                kept_overlap.append(s)
                overlap_chars += scost
            kept_overlap.reverse()
            if kept_overlap:
                chunk_segs = kept_overlap + chunk_segs

        start_sec = float(chunk_segs[0].start_seconds)
        last = chunk_segs[-1]
        end_sec = max(start_sec, float(last.start_seconds + max(0.0, last.duration_seconds)))
        chunks.append((start_sec, end_sec, chunk_segs))

    return chunks


_H3_HEADING_RE = re.compile(r"^###\s+(?:\d+[\.\)]\s*)?(.+?)\s*$")


def _renumber_markdown_subsections(chunks_md: list[str]) -> str:
    """Stitch chunk Markdown outputs and sequentially renumber ### N. headings outside fenced code blocks."""
    out_chunks: list[str] = []
    counter = 0

    for chunk in chunks_md:
        stripped_chunk = chunk.strip()
        if not stripped_chunk:
            continue
        in_fence = False
        new_lines: list[str] = []
        for line in stripped_chunk.splitlines():
            trimmed = line.strip()
            if trimmed.startswith("```") or trimmed.startswith("~~~"):
                in_fence = not in_fence
                new_lines.append(line)
                continue
            if not in_fence:
                m = _H3_HEADING_RE.match(line)
                if m:
                    counter += 1
                    new_lines.append(f"### {counter}. {m.group(1).strip()}")
                    continue
            new_lines.append(line)
        out_chunks.append("\n".join(new_lines))

    return "\n\n".join(out_chunks).strip()


def _partition_visual_notes(
    visual_notes: list[str],
    chunk_frames: "list[ExtractedFrame]",
) -> str:
    """Extract VLM bullet blocks corresponding to chunk_frames."""
    if not chunk_frames:
        return "No screenshot frames in this time window."
    target_paths = {f.relative_path.replace("\\", "/") for f in chunk_frames}
    blocks: list[str] = []
    current_block: list[str] = []

    for note in visual_notes:
        for line in note.splitlines():
            is_top_bullet = bool(re.match(r"^\s*[-*]\s+", line)) and "assets/" in line
            if is_top_bullet and current_block:
                blocks.append("\n".join(current_block))
                current_block = [line]
            elif is_top_bullet:
                current_block = [line]
            elif current_block:
                current_block.append(line)
        if current_block:
            blocks.append("\n".join(current_block))
            current_block = []

    matched = [
        blk
        for blk in blocks
        if any(p in blk.replace("\\", "/") for p in target_paths)
    ]
    if matched:
        return "\n\n".join(matched)

    fallback_notes = [
        note
        for note in visual_notes
        if any(p in note.replace("\\", "/") for p in target_paths)
    ]
    if fallback_notes:
        return "\n\n".join(fallback_notes)
    return "No visual frame notes matched this time window."


def _focus_lens_block(focus_why: str | None) -> str:
    cleaned = (focus_why or "").strip()
    if not cleaned:
        return ""
    return (
        f"PRIORITY FOCUS LENS (--why): {cleaned}\n"
        "Prioritize extracting, verifying, and structuring details that directly serve this goal "
        "while remaining 100% grounded in the video.\n\n"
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
    vlm_workers: int = 3,
    synth_timeout: int = 600,
    progress: bool = True,
    chunk_threshold_chars: int = 55000,
    chunk_target_chars: int = 28000,
    focus_why: str | None = None,
    use_grid: bool = False,
    chunk_overlap_seconds: float = 15.0,
) -> AnalysisResult | None:
    """Two-stage OpenCode NVIDIA NIM analysis: parallel VLM frame reading + Ultra synthesis."""
    if not is_opencode_available():
        return None

    lang = detect_primary_language(video, output_language)
    if len(video.segments) > 250:
        mid = len(video.segments) // 2
        sampled_segs = (
            list(video.segments[:100])
            + list(video.segments[max(0, mid - 25) : mid + 25])
            + list(video.segments[-100:])
        )
    else:
        sampled_segs = list(video.segments)
    tx_fp = compute_fingerprint(*(f"{s.start_seconds:.2f}:{s.text}" for s in sampled_segs))
    fr_fp = compute_fingerprint(*(f"{f.relative_path}:{f.timestamp_seconds:.1f}" for f in frames))
    why_cleaned = (focus_why or "").strip()
    why_fp = compute_fingerprint(why_cleaned) if why_cleaned else "none"
    cfg_fp = compute_fingerprint(
        PROMPT_VERSION,
        str(chunk_target_chars),
        f"{chunk_overlap_seconds:.1f}",
    )
    focus_block = _focus_lens_block(why_cleaned)
    cache_key = (
        f"opencode_{mode}_{_slug_key(vlm_model)}_{_slug_key(synth_model)}"
        f"_{lang}_f{len(frames)}_{tx_fp}_{fr_fp}_{why_fp}_{cfg_fp}"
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
        batches = [
            (batch_idx, frames[batch_idx : batch_idx + batch_size])
            for batch_idx in range(0, len(frames), batch_size)
        ]
        notes_by_pos: dict[int, str] = {}
        uncached: list[tuple[int, int, list[ExtractedFrame], str]] = []
        grid_tag = "g1" if (use_grid and len(frames) > 1) else "g0"

        for pos, (batch_offset, batch) in enumerate(batches):
            batch_cache_key = (
                f"vlm_batch_{_slug_key(vlm_model)}_{lang}_{batch_offset}_{len(batch)}_{fr_fp}_{why_fp}_{grid_tag}_{PROMPT_VERSION}"
            )
            cached_batch = cache.get_json(video.video_id, batch_cache_key) if cache else None
            if cached_batch and cached_batch.get("text"):
                notes_by_pos[pos] = str(cached_batch["text"])
            else:
                uncached.append((pos, batch_offset, batch, batch_cache_key))

        if uncached:
            vlm_t0 = time.monotonic()
            grid_sheets_by_pos: dict[int, Path] = {}
            all_grid_paths: list[Path] = []
            try:
                if use_grid and len(frames) > 1:
                    from youtube_to_md.frames import build_vlm_contact_sheets

                    uncached_frames = [f for _, _, b, _ in uncached for f in b]
                    sheets = build_vlm_contact_sheets(
                        uncached_frames,
                        out_dir_resolved,
                        cols=2,
                        rows=2,
                    )
                    for sheet_path, _sheet_frames in sheets:
                        all_grid_paths.append(sheet_path)
                    if len(sheets) == len(uncached):
                        for (pos, _offset, _b, _bkey), (sheet_path, _sf) in zip(uncached, sheets):
                            grid_sheets_by_pos[pos] = sheet_path

                tile_labels = ("Top-Left", "Top-Right", "Bottom-Left", "Bottom-Right")

                def _run_vlm_batch(
                    pos: int, batch: list[ExtractedFrame], batch_cache_key: str
                ) -> tuple[int, str]:
                    sheet_path = grid_sheets_by_pos.get(pos)
                    if sheet_path is not None and sheet_path.is_file():
                        frame_lines = "\n".join(
                            f"{idx + 1}. Tile **{tile_labels[idx]}** -> File `{f.relative_path}` | Timestamp [{_format_ts(f.timestamp_seconds)}] | Chapter/Hint: {f.caption}"
                            for idx, f in enumerate(batch)
                        )
                        header_line = (
                            "Inspect the attached 2x2 contact sheet grid. Each tile corresponds to the exact original file path below:\n"
                        )
                        batch_files = [sheet_path]
                    else:
                        frame_lines = "\n".join(
                            f"{idx + 1}. File `{f.relative_path}` | Timestamp [{_format_ts(f.timestamp_seconds)}] | Chapter/Hint: {f.caption}"
                            for idx, f in enumerate(batch)
                        )
                        header_line = (
                            "Inspect each attached screenshot in order and extract concrete technical information.\n"
                        )
                        batch_files = [out_dir_resolved / f.relative_path for f in batch]

                    vlm_prompt = (
                        f"{focus_block}"
                        f"{header_line}"
                        f"{_language_rule(lang)}\n"
                        "For EVERY frame listed below, output one concise bullet block starting with its exact `assets/...` file path:\n"
                        "- `<relative_path>` ([MM:SS]) | STATUS: INFORMATIVE or SKIP\n"
                        "  - Mark STATUS: SKIP if the frame is a black transition mask, wipe animation, or pure talking-head with no slide/diagram/UI/code.\n"
                        "  - If INFORMATIVE, transcribe visible slide titles, diagrams/arrows, exact code/CLI commands, UI labels, and exact numbers/units/scale suffixes (preserve B/M/K, %, $, ° verbatim).\n\n"
                        f"Video Title: {video.title}\n"
                        f"Frames:\n{frame_lines}"
                    )
                    try:
                        batch_text = run_opencode_prompt(
                            prompt=vlm_prompt,
                            model=vlm_model,
                            cwd=out_dir_resolved,
                            files=batch_files,
                            timeout=180,
                        )
                    except Exception as exc:  # noqa: BLE001
                        if progress:
                            print(
                                f"Warning: {video.video_id} VLM batch {pos + 1}/{len(batches)} failed: {exc}",
                                file=sys.stderr,
                            )
                        return pos, f"- [VLM batch {pos + 1} unavailable: {exc}]"
                    if cache is not None:
                        cache.set_json(video.video_id, batch_cache_key, {"text": batch_text})
                    return pos, batch_text

                workers = max(1, min(vlm_workers, len(uncached)))
                if workers == 1:
                    for pos, _offset, batch, bkey in uncached:
                        r_pos, text = _run_vlm_batch(pos, batch, bkey)
                        notes_by_pos[r_pos] = text
                else:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        futures = [
                            pool.submit(_run_vlm_batch, pos, batch, bkey)
                            for pos, _offset, batch, bkey in uncached
                        ]
                        for fut in as_completed(futures):
                            r_pos, text = fut.result()
                            notes_by_pos[r_pos] = text

                if progress:
                    print(
                        f"[yt2md] {video.video_id}: VLM {len(uncached)}/{len(batches)} batch(es) in {time.monotonic() - vlm_t0:.1f}s",
                        file=sys.stderr,
                    )
            finally:
                for gp in all_grid_paths:
                    try:
                        gp.unlink(missing_ok=True)
                    except OSError:
                        pass

        visual_notes = [notes_by_pos[pos] for pos in range(len(batches)) if pos in notes_by_pos]

    visual_section = (
        "\n\n".join(visual_notes)
        if visual_notes
        else "No screenshot frames were extracted for this run."
    )
    full_tx = _build_transcript_context(video.segments, max_chars=2_000_000)
    total_chars = len(full_tx) + len(visual_section)
    chunks = (
        _split_segments_into_chunks(
            video,
            max_chunk_chars=chunk_target_chars,
            overlap_seconds=chunk_overlap_seconds,
        )
        if total_chars > chunk_threshold_chars
        else []
    )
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

    if total_chars > chunk_threshold_chars and len(chunks) >= 2:
        if progress:
            print(
                f"[yt2md] {video.video_id}: Long video detected ({total_chars} chars) -> synthesizing in {len(chunks)} chronological chunk(s)",
                file=sys.stderr,
            )

        chunk_jobs: list[tuple[int, float, float, list[TranscriptSegment], list[ExtractedFrame], str]] = []
        for idx, (c_start, c_end, c_segs) in enumerate(chunks):
            lo = 0.0 if idx == 0 else c_start
            if idx + 1 < len(chunks):
                hi = chunks[idx + 1][0]
                c_frames = [f for f in frames if lo <= f.timestamp_seconds < hi]
            else:
                c_frames = [f for f in frames if f.timestamp_seconds >= lo]
            c_visual = _partition_visual_notes(visual_notes, c_frames)
            chunk_jobs.append((idx, c_start, c_end, c_segs, c_frames, c_visual))

        synth_t0 = time.monotonic()
        chunk_results: dict[int, tuple[str, list[str], str, bool]] = {}

        def _run_chunk(
            idx: int,
            c_start: float,
            c_end: float,
            c_segs: list[TranscriptSegment],
            c_frames: list[ExtractedFrame],
            c_visual: str,
        ) -> tuple[int, str, list[str], str, bool]:
            c_tx = _build_transcript_context(c_segs, max_chars=max(chunk_target_chars + 4000, 60000))
            c_fp = compute_fingerprint(
                PROMPT_VERSION,
                mode,
                synth_model,
                lang,
                str(idx),
                why_fp,
                c_tx,
                *(f.relative_path for f in c_frames),
            )
            c_cache_key = f"opencode_chunk_{mode}_{_slug_key(synth_model)}_{lang}_{idx}_{c_fp}"
            if cache is not None:
                cached_c = cache.get_json(video.video_id, c_cache_key)
                if cached_c and cached_c.get("markdown_body"):
                    return (
                        idx,
                        str(cached_c["markdown_body"]),
                        [str(t) for t in cached_c.get("semantic_tags", [])],
                        str(cached_c.get("model_used", synth_model)),
                        False,
                    )

            lo = 0.0 if idx == 0 else c_start
            if idx + 1 < len(chunks):
                hi = chunks[idx + 1][0]
                c_chapters = [ch for ch in video.chapters if lo <= ch.start_seconds < hi]
            else:
                c_chapters = [ch for ch in video.chapters if ch.start_seconds >= lo]
            c_chapters_ctx = (
                "\n".join(f"- [{_format_ts(ch.start_seconds)}] {ch.title}" for ch in c_chapters)
                if c_chapters
                else f"Chronological window [{_format_ts(c_start)} - {_format_ts(c_end)}]"
            )
            c_frame_catalog = (
                "\n".join(
                    f"- `![{_format_ts(f.timestamp_seconds)} - <Kısa Açıklama>]({f.relative_path})`"
                    for f in c_frames
                )
                if c_frames
                else "None"
            )
            chunk_prompt = (
                f"{focus_block}"
                f"{mode_goal}\n"
                f"Focus strictly on Chronological Part {idx + 1} of {len(chunks)} "
                f"(time window [{_format_ts(c_start)}] – [{_format_ts(c_end)}]).\n"
                f"{lang_rule}\n\n"
                "Formatting & Quality Rules:\n"
                "1. Start directly with `### 1. ...` numbered subsections (do NOT repeat the video title as H1/H2).\n"
                "2. Cover EVERY chapter/topic inside this chronological window in full technical depth.\n"
                "3. Chunk boundaries may fall mid-sentence — continue seamlessly from the prior chronological window without repeating prior headings.\n"
                "4. Embed informative frames from this window's Available Frame Markdown Links INLINE "
                "using `![MM:SS - Açıklama](assets/...)`. Embed each frame path AT MOST ONCE; omit `STATUS: SKIP`.\n"
                "5. For visible technical commands, CLI flags, names, URLs, and numbers in frames, cross-check against transcript spelling for high OCR accuracy.\n"
                "6. Put real shell/CLI commands or code in ```bash / ```python blocks, and prompts in ```text blocks.\n"
                "7. Include ```mermaid ONLY for genuine multi-step architectures/pipelines/workflows.\n"
                "8. Keep numbers, units, and scale suffixes (`B`/`M`/`K`, `%`, `$`) accurate.\n"
                "9. End with a single JSON code block listing 3–5 domain tags for this part:\n"
                '```json\n{"tags": ["concept-1", "concept-2"]}\n```\n\n'
                f"Video Title: {video.title}\n"
                f"Channel: {video.channel}\n"
                f"Part Window: [{_format_ts(c_start)}] – [{_format_ts(c_end)}] (Part {idx + 1}/{len(chunks)})\n\n"
                f"Chapters in this Window:\n{c_chapters_ctx}\n\n"
                f"Available Frame Markdown Links:\n{c_frame_catalog}\n\n"
                f"Visual Frame Inspection Notes:\n{c_visual}\n\n"
                f"Timestamped Transcript (Part {idx + 1}/{len(chunks)}):\n{c_tx}"
            )

            used_m = synth_model
            chunk_fallback = False
            try:
                raw_c = run_opencode_prompt(
                    prompt=chunk_prompt,
                    model=used_m,
                    cwd=out_dir_resolved,
                    timeout=synth_timeout,
                )
            except Exception as first_exc:
                if used_m == vlm_model:
                    if progress:
                        print(
                            f"Warning: {video.video_id} chunk {idx + 1}/{len(chunks)} failed: {first_exc}",
                            file=sys.stderr,
                        )
                    fallback_heading = (
                        f"### {idx + 1}. [Bölüm özeti alınamadı: {_format_ts(c_start)}–{_format_ts(c_end)}]"
                        if lang.startswith("tr")
                        else f"### {idx + 1}. [Section summary unavailable: {_format_ts(c_start)}–{_format_ts(c_end)}]"
                    )
                    return idx, f"{fallback_heading}\n\n_Error: {first_exc}_", [], used_m, False
                used_m = vlm_model
                chunk_fallback = True
                try:
                    raw_c = run_opencode_prompt(
                        prompt=chunk_prompt,
                        model=used_m,
                        cwd=out_dir_resolved,
                        timeout=synth_timeout,
                    )
                except Exception as second_exc:
                    if progress:
                        print(
                            f"Warning: {video.video_id} chunk {idx + 1}/{len(chunks)} failed: {second_exc}",
                            file=sys.stderr,
                        )
                    fallback_heading = (
                        f"### {idx + 1}. [Bölüm özeti alınamadı: {_format_ts(c_start)}–{_format_ts(c_end)}]"
                        if lang.startswith("tr")
                        else f"### {idx + 1}. [Section summary unavailable: {_format_ts(c_start)}–{_format_ts(c_end)}]"
                    )
                    return idx, f"{fallback_heading}\n\n_Error: {second_exc}_", [], used_m, False

            c_md, _c_hints, c_tags = _parse_analysis_tail_json(raw_c)
            if cache is not None and c_md and not chunk_fallback:
                cache.set_json(
                    video.video_id,
                    c_cache_key,
                    {"markdown_body": c_md, "semantic_tags": c_tags, "model_used": used_m},
                )
            return idx, c_md, c_tags, used_m, chunk_fallback

        chunk_workers = min(2, len(chunk_jobs))
        with ThreadPoolExecutor(max_workers=chunk_workers) as pool:
            futures = [pool.submit(_run_chunk, *job) for job in chunk_jobs]
            for fut in as_completed(futures):
                c_idx, c_md, c_tags, c_model, c_fb = fut.result()
                chunk_results[c_idx] = (c_md, c_tags, c_model, c_fb)

        if progress:
            print(
                f"[yt2md] {video.video_id}: Chunked Synth ({len(chunks)} chunks) in {time.monotonic() - synth_t0:.1f}s",
                file=sys.stderr,
            )

        ordered_mds = [chunk_results[i][0] for i in range(len(chunks)) if i in chunk_results]
        md_body = _renumber_markdown_subsections(ordered_mds)
        tags: list[str] = []
        used_models: list[str] = []
        used_fallback = False
        for i in range(len(chunks)):
            if i not in chunk_results:
                continue
            for t in chunk_results[i][1]:
                if t not in tags:
                    tags.append(t)
                    if len(tags) >= 7:
                        break
            m_name = chunk_results[i][2]
            if m_name and m_name not in used_models:
                used_models.append(m_name)
            if chunk_results[i][3]:
                used_fallback = True
        used_synth = ", ".join(used_models) if used_models else synth_model
    else:
        transcript_ctx = _build_transcript_context(video.segments, max_chars=80000)
        chapters_ctx = _build_chapters_context(video)
        frame_catalog = (
            "\n".join(
                f"- `![{_format_ts(f.timestamp_seconds)} - <Kısa Açıklama>]({f.relative_path})`"
                for f in frames
            )
            if frames
            else "None"
        )
        synth_prompt = (
            f"{focus_block}"
            f"{mode_goal}\n"
            f"{lang_rule}\n\n"
            "Formatting & Quality Rules:\n"
            "1. Start directly with `### 1. ...` numbered subsections (do NOT repeat the video title as H1/H2).\n"
            "2. Cover EVERY chapter/major section across the whole timeline; never truncate or skip the ending.\n"
            "3. Embed informative frames INLINE directly inside the exact section where that slide/UI/diagram is discussed "
            "using `![MM:SS - Açıklama](assets/...)`. Embed each available frame path AT MOST ONCE across the entire document; "
            "never repeat the same image path in multiple sections, and omit frames marked `STATUS: SKIP`.\n"
            "4. For visible technical commands, CLI flags, names, URLs, and numbers in frames, cross-check against transcript spelling for high OCR accuracy.\n"
            "5. Put real shell/CLI commands or code in ```bash / ```python blocks, and natural-language chat prompts in ```text blocks "
            "(never put conversational sentences inside ```bash).\n"
            "6. Include a valid ```mermaid block ONLY when the video genuinely presents a multi-step architecture, data/control pipeline, or state workflow (quote labels with parentheses/special chars, e.g. `A[\"Label (Info)\"]`); never draw decorative Mermaid boxes for plain bullet summaries or score lists.\n"
            "7. Keep every numeric figure, unit, and scale suffix (e.g., `428B` vs `428M`, `23B` vs `23M`, costs, scores, percentages) 100% consistent across prose, tables, and image alt captions (never convert billions/milyar/`B` into `M`), and avoid mixed-case Turkish typos (e.g., write `Evrim`, never `Evrİm`).\n"
            "8. End with a single JSON code block listing 5–7 domain-specific tags (no filler words like 'yani', 'sekilde', 'bak'):\n"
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
        used_fallback = False
        synth_t0 = time.monotonic()
        try:
            raw_output = run_opencode_prompt(
                prompt=synth_prompt,
                model=used_synth,
                cwd=out_dir_resolved,
                timeout=synth_timeout,
            )
        except Exception:
            if used_synth == vlm_model:
                raise
            used_synth = vlm_model
            used_fallback = True
            raw_output = run_opencode_prompt(
                prompt=synth_prompt,
                model=used_synth,
                cwd=out_dir_resolved,
                timeout=synth_timeout,
            )
        if progress:
            print(
                f"[yt2md] {video.video_id}: Synth ({used_synth}) in {time.monotonic() - synth_t0:.1f}s",
                file=sys.stderr,
            )

        md_body, _hints, tags = _parse_analysis_tail_json(raw_output)
    model_label = f"{vlm_model} + {used_synth}" if frames else used_synth
    result = AnalysisResult(
        markdown_body=md_body,
        keyframes=[],
        model_used=model_label,
        semantic_tags=tags,
    )
    if cache is not None and not used_fallback:
        cache.set_json(video.video_id, cache_key, result)
    return result


def synthesize_videos_with_opencode(
    videos: list[VideoData],
    analyses: dict[str, AnalysisResult],
    out_dir: Path,
    synth_model: str = DEFAULT_SYNTH_MODEL,
    output_language: str | None = None,
    cache: LocalCache | None = None,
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
        batch_fp = compute_fingerprint(synth_model, lang, str(batch_idx or 0), *summaries)
        cache_key = f"opencode_map_{batch_fp}"
        if cache is not None:
            cached = cache.get_json("_cross", cache_key)
            if cached and cached.get("text"):
                return str(cached["text"])

        scope = f"Batch {batch_idx} of " if batch_idx is not None else ""
        prompt = (
            f"Synthesize this {scope}YouTube video group into a unified Markdown knowledge report. "
            f"{lang_rule} "
            "Include: 1) Shared Themes & Agreements (citing video IDs and [MM:SS] timestamps), "
            "2) Complementary or Contrasting Approaches, 3) Recommended Learning Path / Takeaways.\n\n"
            + "\n\n".join(summaries)
        )
        out = run_opencode_prompt(prompt=prompt, model=synth_model, cwd=cwd_resolved, timeout=450)
        if cache is not None and out:
            cache.set_json("_cross", cache_key, {"text": out})
        return out

    if len(videos) <= 10:
        return _summarize_batch(videos) or None

    mapped: list[str] = []
    for idx in range(0, len(videos), 8):
        try:
            part = _summarize_batch(videos[idx : idx + 8], batch_idx=(idx // 8) + 1)
            if part:
                mapped.append(part)
        except Exception as exc:  # noqa: BLE001
            print(f"Warning: OpenCode Map batch {(idx // 8) + 1} failed: {exc}", file=sys.stderr)
    if not mapped:
        return None

    reduce_fp = compute_fingerprint(synth_model, lang, "reduce", *mapped)
    reduce_key = f"opencode_reduce_{reduce_fp}"
    if cache is not None:
        cached_reduce = cache.get_json("_cross", reduce_key)
        if cached_reduce and cached_reduce.get("text"):
            return str(cached_reduce["text"])

    reduce_prompt = (
        f"Perform the final Reduce synthesis across {len(videos)} YouTube videos "
        f"({len(mapped)} batch reports). {lang_rule} "
        "Preserve key video IDs and [MM:SS] timestamps, highlighting overarching themes, contrasts, "
        "and a unified learning roadmap.\n\n"
        + "\n\n---\n\n".join(mapped)
    )
    final_text = (
        run_opencode_prompt(prompt=reduce_prompt, model=synth_model, cwd=cwd_resolved, timeout=450)
        or ""
    )
    if cache is not None and final_text:
        cache.set_json("_cross", reduce_key, {"text": final_text})
    return final_text or None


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
        media_file = _pick_completed_media_file(tmp_path)
        if media_file is None:
            raise RuntimeError("No video file produced by yt-dlp.")

        with gemini_uploaded_file(
            client,
            media_file,
            poll_interval=5.0,
            timeout_seconds=300.0,
        ) as uploaded:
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
    model: str = DEFAULT_GEMINI_MODEL,
    cache: LocalCache | None = None,
    download_fallback: bool = False,
    output_language: str | None = None,
    focus_why: str | None = None,
) -> AnalysisResult | None:
    """Analyze a video with Gemini Interactions API, grounded on its transcript."""
    if not is_gemini_available():
        return None

    lang = detect_primary_language(video, output_language)
    why_cleaned = (focus_why or "").strip()
    why_fp = compute_fingerprint(why_cleaned) if why_cleaned else "none"
    tx_fp = compute_fingerprint(
        PROMPT_VERSION,
        *(f"{s.start_seconds:.2f}:{s.text}" for s in video.segments),
    )
    focus_block = _focus_lens_block(why_cleaned)
    cache_key = f"analysis_{mode}_{model}_{lang}_{why_fp}_{tx_fp}"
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
        f"{focus_block}"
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
    model: str = DEFAULT_GEMINI_MODEL,
    output_language: str | None = None,
    cache: LocalCache | None = None,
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
        batch_fp = compute_fingerprint(model, str(output_language or ""), str(batch_idx or 0), *summaries)
        cache_key = f"gemini_map_{batch_fp}"
        if cache is not None:
            cached = cache.get_json("_cross", cache_key)
            if cached and cached.get("text"):
                return str(cached["text"])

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
        out = (getattr(interaction, "output_text", None) or "").strip()
        if cache is not None and out:
            cache.set_json("_cross", cache_key, {"text": out})
        return out

    if len(videos) <= 10:
        text = _summarize_batch(videos)
        return text or None

    batch_size = 8
    mapped_summaries: list[str] = []
    for idx in range(0, len(videos), batch_size):
        batch = videos[idx : idx + batch_size]
        try:
            batch_text = _summarize_batch(batch, batch_idx=(idx // batch_size) + 1)
            if batch_text:
                mapped_summaries.append(batch_text)
        except Exception as exc:  # noqa: BLE001
            print(f"Warning: Gemini Map batch {(idx // batch_size) + 1} failed: {exc}", file=sys.stderr)

    if not mapped_summaries:
        return None

    reduce_fp = compute_fingerprint(model, str(output_language or ""), "reduce", *mapped_summaries)
    reduce_key = f"gemini_reduce_{reduce_fp}"
    if cache is not None:
        cached_reduce = cache.get_json("_cross", reduce_key)
        if cached_reduce and cached_reduce.get("text"):
            return str(cached_reduce["text"])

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
    if cache is not None and final_text:
        cache.set_json("_cross", reduce_key, {"text": final_text})
    return final_text or None
