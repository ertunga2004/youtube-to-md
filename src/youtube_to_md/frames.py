"""Video frame extraction, scene detection, contact sheets, SponsorBlock avoidance, and dHash deduplication."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from youtube_to_md.analyzer import KeyframeHint
from youtube_to_md.audio_transcribe import _pick_completed_media_file
from youtube_to_md.metadata import SponsorSegment, _find_yt_dlp_cmd
from youtube_to_md.transcript import VideoData

_PTS_TIME_RE = re.compile(r"pts_time:(\d+(?:\.\d+)?)")


@dataclass(frozen=True)
class ExtractedFrame:
    """Represents a saved PNG frame linked from Markdown."""

    timestamp_seconds: float
    caption: str
    relative_path: str


def _frame_filename(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}_{minutes:02d}_{secs:02d}.png"
    return f"{minutes:02d}_{secs:02d}.png"


def _format_ts_label(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def compute_frame_dhash(image_path: Path, ffmpeg_exe: str) -> int | None:
    """Compute a 64-bit difference hash (dHash) via ffmpeg 9x8 grayscale raw output."""
    cmd = [
        ffmpeg_exe,
        "-v",
        "error",
        "-i",
        str(image_path),
        "-vf",
        "scale=9:8,format=gray",
        "-f",
        "rawvideo",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    if proc.returncode != 0 or len(proc.stdout) != 72:
        return None

    raw = proc.stdout
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if raw[offset + col] < raw[offset + col + 1] else 0)
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    """Return Hamming distance between two 64-bit integer hashes."""
    return (h1 ^ h2).bit_count()


def deduplicate_frames(
    frames: list[ExtractedFrame],
    out_dir: Path,
    ffmpeg_exe: str | None = None,
    threshold: int = 6,
    dedup_window: int = 4,
) -> list[ExtractedFrame]:
    """Drop subsequent near-duplicate frames whose dHash Hamming distance <= threshold."""
    if len(frames) <= 1:
        return list(frames)

    exe = ffmpeg_exe or shutil.which("ffmpeg")
    if not exe:
        return list(frames)

    kept: list[ExtractedFrame] = []
    kept_hashes: list[int] = []
    for frame in frames:
        img_path = out_dir / frame.relative_path
        if not img_path.is_file():
            kept.append(frame)
            continue
        frame_hash = compute_frame_dhash(img_path, exe)
        if frame_hash is None:
            kept.append(frame)
            continue
        window_hashes = kept_hashes[-dedup_window:] if dedup_window > 0 else kept_hashes
        if any(hamming_distance(frame_hash, prev_hash) <= threshold for prev_hash in window_hashes):
            continue
        kept.append(frame)
        kept_hashes.append(frame_hash)
    return kept


def detect_scene_timestamps(
    input_source: str,
    ffmpeg_exe: str,
    threshold: float = 0.30,
    max_frames: int = 16,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    timeout_seconds: int = 120,
) -> list[float]:
    """Detect visual scene-change timestamps via ffmpeg select+showinfo filter."""
    cmd = [ffmpeg_exe]
    offset = 0.0
    if start_seconds is not None and start_seconds > 0.0:
        offset = float(start_seconds)
        cmd.extend(["-ss", f"{offset:.2f}"])
    cmd.extend(["-i", input_source])
    if end_seconds is not None and end_seconds > 0.0:
        if offset > 0.0:
            dur = max(0.1, float(end_seconds) - offset)
            cmd.extend(["-t", f"{dur:.2f}"])
        else:
            cmd.extend(["-to", f"{float(end_seconds):.2f}"])
    cmd.extend(
        [
            "-vf",
            f"select='gt(scene,{threshold})',showinfo",
            "-vsync",
            "vfr",
            "-f",
            "null",
            "-",
        ]
    )
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []

    if proc.returncode != 0 and not proc.stderr:
        return []

    timestamps: list[float] = []
    for raw_match in _PTS_TIME_RE.findall(proc.stderr or ""):
        try:
            ts = round(offset + float(raw_match), 1)
        except ValueError:
            continue
        if start_seconds is not None and ts < start_seconds:
            continue
        if end_seconds is not None and ts > end_seconds:
            continue
        if not timestamps or abs(ts - timestamps[-1]) >= 1.5:
            timestamps.append(ts)

    if len(timestamps) > max_frames > 0:
        indices = sorted(
            {
                round(i * (len(timestamps) - 1) / max(1, max_frames - 1))
                for i in range(max_frames)
            }
        )
        timestamps = [timestamps[idx] for idx in indices]
    return timestamps


def _adjust_timestamp_for_sponsors(
    ts: float,
    sponsor_segments: list[SponsorSegment],
    duration: float,
    chapter_end: float | None = None,
) -> float | None:
    """Shift timestamp past any overlapping SponsorBlock interval, or return None if unrecoverable."""
    if not sponsor_segments:
        return ts

    current = ts
    ordered = sorted(sponsor_segments, key=lambda s: (s.start_seconds, s.end_seconds))
    for _ in range(len(ordered) + 1):
        overlapping = next(
            (sp for sp in ordered if sp.start_seconds <= current <= sp.end_seconds),
            None,
        )
        if overlapping is None:
            return current
        current = round(overlapping.end_seconds + 2.0, 1)
        if chapter_end is not None and chapter_end > 0.0 and current >= chapter_end:
            return None
        if duration > 0.0 and current >= duration:
            return None
    return None


def select_target_keyframes(
    video: VideoData,
    hints: list[KeyframeHint] | None = None,
    max_frames: int = 10,
    sponsor_segments: list[SponsorSegment] | None = None,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
) -> list[KeyframeHint]:
    """Choose up to max_frames settled timestamps across the video/window, avoiding SponsorBlock spans."""
    sponsors = list(sponsor_segments or [])
    duration = video.duration_seconds
    if duration <= 0.0 and video.segments:
        last = video.segments[-1]
        duration = last.start_seconds + last.duration_seconds

    has_window = start_seconds is not None or end_seconds is not None
    win_start = max(0.0, float(start_seconds)) if start_seconds is not None else 0.0
    win_end = float(end_seconds) if end_seconds is not None else (duration if duration > 0.0 else None)

    if hints:
        filtered_hints = hints
        if has_window:
            filtered_hints = [
                h
                for h in hints
                if h.timestamp_seconds >= win_start
                and (win_end is None or h.timestamp_seconds <= win_end)
            ]
        if not sponsors:
            return filtered_hints[:max_frames]
        adjusted_hints: list[KeyframeHint] = []
        for hint in filtered_hints:
            adj = _adjust_timestamp_for_sponsors(hint.timestamp_seconds, sponsors, duration)
            if adj is not None and (win_end is None or adj <= win_end):
                adjusted_hints.append(KeyframeHint(timestamp_seconds=adj, caption=hint.caption))
            if len(adjusted_hints) >= max_frames:
                break
        return adjusted_hints

    if video.chapters:
        chapters = list(video.chapters)
        if has_window:
            windowed_chapters = []
            for ch in chapters:
                ch_end = (
                    ch.end_seconds
                    if ch.end_seconds > ch.start_seconds
                    else (win_end if win_end is not None else ch.start_seconds + 10.0)
                )
                if ch_end > win_start and (win_end is None or ch.start_seconds <= win_end):
                    windowed_chapters.append(ch)
            chapters = windowed_chapters

        if len(chapters) > max_frames > 0:
            indices = sorted(
                {
                    round(i * (len(chapters) - 1) / max(1, max_frames - 1))
                    for i in range(max_frames)
                }
            )
            selected = [chapters[idx] for idx in indices]
        else:
            selected = chapters

        keyframes: list[KeyframeHint] = []
        for ch in selected:
            if ch.end_seconds > ch.start_seconds + 2.0:
                settled = min(ch.start_seconds + 4.0, (ch.start_seconds + ch.end_seconds) / 2.0)
            else:
                settled = ch.start_seconds + 3.0
                if duration > 4.0:
                    settled = min(settled, duration - 1.0)
                else:
                    settled = ch.start_seconds

            if has_window:
                settled = max(win_start, settled)
                if win_end is not None and settled > win_end:
                    settled = max(win_start, win_end - 0.5)

            settled = round(max(0.0, settled), 1)
            eff_end = win_end if win_end is not None else (duration if duration > 0.0 else 0.0)
            adj = _adjust_timestamp_for_sponsors(
                settled,
                sponsors,
                eff_end,
                chapter_end=ch.end_seconds if ch.end_seconds > ch.start_seconds else None,
            )
            if adj is not None and (not has_window or (adj >= win_start and (win_end is None or adj <= win_end))):
                keyframes.append(KeyframeHint(timestamp_seconds=adj, caption=ch.title))
        if keyframes or not has_window:
            return keyframes

    if has_window and win_end is not None and win_end > win_start:
        count = min(max_frames, 8)
        span = win_end - win_start
        step = span / (count + 1)
        win_result: list[KeyframeHint] = []
        for i in range(count):
            ts = round(win_start + step * (i + 1), 1)
            adj = _adjust_timestamp_for_sponsors(ts, sponsors, win_end)
            if adj is not None and adj <= win_end:
                win_result.append(KeyframeHint(timestamp_seconds=adj, caption=f"Key moment {i + 1}"))
        return win_result

    if duration <= 0.0:
        adj0 = _adjust_timestamp_for_sponsors(win_start, sponsors, duration)
        return (
            [KeyframeHint(timestamp_seconds=adj0, caption="Opening frame")]
            if adj0 is not None
            else []
        )

    eff_start = win_start if has_window else 0.0
    eff_end = win_end if (has_window and win_end is not None and win_end > eff_start) else duration
    span = max(0.0, eff_end - eff_start)
    count = min(max_frames, 8)
    step = span / (count + 1)
    result: list[KeyframeHint] = []
    for i in range(count):
        ts = round(eff_start + step * (i + 1), 1)
        adj = _adjust_timestamp_for_sponsors(ts, sponsors, eff_end)
        if adj is not None:
            result.append(KeyframeHint(timestamp_seconds=adj, caption=f"Key moment {i + 1}"))
    return result


def _extract_single_frame(
    ffmpeg_exe: str,
    input_source: str,
    hint: KeyframeHint,
    assets_dir: Path,
    video_id: str,
    timeout_seconds: int = 60,
    retries: int = 1,
    frame_width: int = 1280,
) -> ExtractedFrame | None:
    """Extract a single PNG frame via ffmpeg -ss with bounded per-frame retry."""
    fname = _frame_filename(hint.timestamp_seconds)
    dest = assets_dir / fname
    clamped_width = max(320, int(frame_width))
    ff_cmd = [
        ffmpeg_exe,
        "-y",
        "-ss",
        f"{max(0.0, hint.timestamp_seconds):.2f}",
        "-i",
        input_source,
        "-frames:v",
        "1",
        "-vf",
        f"scale='min({clamped_width},iw)':-2",
        "-compression_level",
        "6",
        str(dest),
    ]
    attempts = max(1, retries + 1)
    for _ in range(attempts):
        try:
            ff_proc = subprocess.run(
                ff_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if ff_proc.returncode == 0 and dest.exists() and dest.stat().st_size > 0:
            rel = f"assets/{video_id}/{fname}"
            return ExtractedFrame(
                timestamp_seconds=hint.timestamp_seconds,
                caption=hint.caption,
                relative_path=rel,
            )
    return None


def _extract_from_input(
    ffmpeg_exe: str,
    input_source: str,
    targets: list[KeyframeHint],
    assets_dir: Path,
    video_id: str,
    timeout_seconds: int = 60,
    max_workers: int = 4,
    retries: int = 1,
    frame_width: int = 1280,
) -> list[ExtractedFrame]:
    """Run parallel ffmpeg -ss extraction for target timestamps against a file or stream URL."""
    if not targets:
        return []

    worker_count = max(1, min(max_workers, len(targets)))
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = [
            pool.submit(
                _extract_single_frame,
                ffmpeg_exe,
                input_source,
                hint,
                assets_dir,
                video_id,
                timeout_seconds,
                retries,
                frame_width,
            )
            for hint in targets
        ]
        results = [fut.result() for fut in futures]

    return [frame for frame in results if frame is not None]


def _resolve_stream_url(cmd_prefix: list[str], canonical_url: str) -> str | None:
    """Resolve a direct HTTP video stream URL via yt-dlp -g for fast range-seeking."""
    cmd = [
        *cmd_prefix,
        "-g",
        "-f",
        "bestvideo[height<=720][ext=mp4]/best[height<=720]/best",
        "--no-playlist",
        "--no-warnings",
        canonical_url,
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().splitlines()[0].strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def _order_frames_by_targets(
    targets: list[KeyframeHint],
    frame_map: dict[str, ExtractedFrame],
) -> list[ExtractedFrame]:
    ordered: list[ExtractedFrame] = []
    seen_paths: set[str] = set()
    for hint in targets:
        fname = _frame_filename(hint.timestamp_seconds)
        for key, frame in frame_map.items():
            if key.endswith(f"/{fname}") and key not in seen_paths:
                ordered.append(frame)
                seen_paths.add(key)
                break
    for key, frame in frame_map.items():
        if key not in seen_paths:
            ordered.append(frame)
            seen_paths.add(key)
    return ordered


def build_vlm_contact_sheets(
    frames: list[ExtractedFrame],
    out_dir: Path,
    ffmpeg_exe: str | None = None,
    cols: int = 2,
    rows: int = 2,
    tile_width: int = 640,
) -> list[tuple[Path, list[ExtractedFrame]]]:
    """Combine extracted PNG frames into compact cols x rows contact sheets using pure ffmpeg."""
    if not frames:
        return []

    exe = ffmpeg_exe or shutil.which("ffmpeg")
    if not exe:
        return []

    cols_n = max(1, int(cols))
    rows_n = max(1, int(rows))
    per_sheet = cols_n * rows_n
    tile_w = max(160, int(tile_width))
    tile_h = max(90, int(round(tile_w * 9 / 16)))
    if tile_h % 2 == 1:
        tile_h += 1

    parts = Path(frames[0].relative_path).parts
    video_id = parts[1] if len(parts) >= 2 else "video"
    sheets_dir = out_dir / "assets" / video_id
    sheets_dir.mkdir(parents=True, exist_ok=True)

    sheets: list[tuple[Path, list[ExtractedFrame]]] = []
    for sheet_idx, start_idx in enumerate(range(0, len(frames), per_sheet), start=1):
        chunk = [f for f in frames[start_idx : start_idx + per_sheet] if (out_dir / f.relative_path).is_file()]
        if not chunk:
            continue
        sheet_path = sheets_dir / f".yt2md_grid_{sheet_idx}.png"

        cmd: list[str] = [exe, "-y", "-v", "error"]
        filter_parts: list[str] = []
        for idx, frame in enumerate(chunk):
            cmd.extend(["-i", str((out_dir / frame.relative_path).resolve())])
            filter_parts.append(
                f"[{idx}:v]scale={tile_w}:{tile_h}:force_original_aspect_ratio=decrease,"
                f"pad={tile_w}:{tile_h}:(ow-iw)/2:(oh-ih)/2:black,setsar=1[t{idx}]"
            )
        for blank_idx in range(len(chunk), per_sheet):
            filter_parts.append(f"color=c=black:s={tile_w}x{tile_h}:d=1[t{blank_idx}]")

        row_labels: list[str] = []
        for r in range(rows_n):
            row_inputs = "".join(f"[t{r * cols_n + c}]" for c in range(cols_n))
            if cols_n == 1:
                row_labels.append(f"[t{r * cols_n}]")
            else:
                lbl = f"[r{r}]"
                filter_parts.append(f"{row_inputs}hstack=inputs={cols_n}{lbl}")
                row_labels.append(lbl)

        if rows_n == 1:
            out_label = row_labels[0]
        else:
            out_label = "[grid]"
            filter_parts.append(f"{''.join(row_labels)}vstack=inputs={rows_n}{out_label}")

        cmd.extend(
            [
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                out_label,
                "-frames:v",
                "1",
                str(sheet_path),
            ]
        )
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if proc.returncode == 0 and sheet_path.is_file() and sheet_path.stat().st_size > 0:
            sheets.append((sheet_path, list(chunk)))

    return sheets


def _scene_targets_from_timestamps(
    timestamps: list[float],
    sponsors: list[SponsorSegment],
    duration: float,
) -> list[KeyframeHint]:
    targets: list[KeyframeHint] = []
    for ts in timestamps:
        adj = _adjust_timestamp_for_sponsors(ts, sponsors, duration)
        if adj is not None:
            targets.append(
                KeyframeHint(timestamp_seconds=adj, caption=f"Scene at {_format_ts_label(adj)}")
            )
    return targets


def extract_video_frames(
    video: VideoData,
    out_dir: Path,
    hints: list[KeyframeHint] | None = None,
    max_frames: int = 10,
    max_workers: int = 4,
    force: bool = False,
    stream_url: str | None = None,
    sponsor_segments: list[SponsorSegment] | None = None,
    dedup: bool = True,
    dedup_threshold: int = 6,
    frame_width: int = 1280,
    dedup_window: int = 4,
    local_media_path: Path | None = None,
    scene_detect: bool = False,
    scene_threshold: float = 0.30,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
) -> list[ExtractedFrame]:
    """Extract PNG frames via disk cache, local file, or YouTube stream-seek with dedup."""
    effective_sponsors = (
        sponsor_segments
        if sponsor_segments is not None
        else getattr(video, "sponsor_segments", None)
    )
    sponsors_list = list(effective_sponsors or [])
    ffmpeg_exe = shutil.which("ffmpeg")

    cmd_prefix: list[str] | None = None
    resolved_stream = ""
    if local_media_path is not None:
        resolved_stream = str(local_media_path)
    elif scene_detect and hints is None and ffmpeg_exe:
        cmd_prefix = _find_yt_dlp_cmd()
        resolved_stream = (stream_url or "").strip()
        if not resolved_stream and cmd_prefix is not None:
            resolved_stream = _resolve_stream_url(cmd_prefix, video.canonical_url) or ""

    targets: list[KeyframeHint] = []
    if scene_detect and hints is None and ffmpeg_exe and resolved_stream:
        scene_ts = detect_scene_timestamps(
            resolved_stream,
            ffmpeg_exe,
            threshold=scene_threshold,
            max_frames=max_frames,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
        )
        if scene_ts:
            targets = _scene_targets_from_timestamps(
                scene_ts,
                sponsors_list,
                end_seconds if end_seconds is not None else video.duration_seconds,
            )

    if not targets:
        targets = select_target_keyframes(
            video,
            hints=hints,
            max_frames=max_frames,
            sponsor_segments=effective_sponsors,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
        )
    if not targets:
        return []

    assets_dir = out_dir / "assets" / video.video_id
    assets_dir.mkdir(parents=True, exist_ok=True)
    effective_width = max(320, int(frame_width))
    meta_path = assets_dir / ".frame_meta.json"
    recorded_width: int | None = None
    if meta_path.is_file():
        try:
            meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta_obj, dict) and meta_obj.get("frame_width") is not None:
                recorded_width = int(meta_obj["frame_width"])
        except (OSError, ValueError, TypeError):
            recorded_width = None
    width_changed = (
        (recorded_width is not None and recorded_width != effective_width)
        or (recorded_width is None and effective_width != 1280)
    )

    frame_map: dict[str, ExtractedFrame] = {}
    missing_targets: list[KeyframeHint] = []
    for hint in targets:
        fname = _frame_filename(hint.timestamp_seconds)
        dest = assets_dir / fname
        rel = f"assets/{video.video_id}/{fname}"
        if not force and not width_changed and dest.is_file() and dest.stat().st_size > 0:
            frame_map[rel] = ExtractedFrame(
                timestamp_seconds=hint.timestamp_seconds,
                caption=hint.caption,
                relative_path=rel,
            )
        else:
            missing_targets.append(hint)

    def _record_frame_width_meta() -> None:
        tmp_meta = assets_dir / ".frame_meta.json.tmp"
        try:
            tmp_meta.write_text(
                json.dumps({"frame_width": effective_width}),
                encoding="utf-8",
            )
            os.replace(tmp_meta, meta_path)
        except OSError:
            pass

    if not missing_targets:
        ordered = _order_frames_by_targets(targets, frame_map)
        return (
            deduplicate_frames(
                ordered,
                out_dir,
                ffmpeg_exe=ffmpeg_exe,
                threshold=dedup_threshold,
                dedup_window=dedup_window,
            )
            if dedup
            else ordered
        )

    if not ffmpeg_exe:
        return _order_frames_by_targets(targets, frame_map)

    if local_media_path is not None:
        local_frames = _extract_from_input(
            ffmpeg_exe,
            str(local_media_path),
            missing_targets,
            assets_dir,
            video.video_id,
            max_workers=max_workers,
            frame_width=frame_width,
        )
        for frame in local_frames:
            frame_map[frame.relative_path] = frame
        if local_frames:
            _record_frame_width_meta()
        ordered = _order_frames_by_targets(targets, frame_map)
        if dedup:
            return deduplicate_frames(
                ordered,
                out_dir,
                ffmpeg_exe=ffmpeg_exe,
                threshold=dedup_threshold,
                dedup_window=dedup_window,
            )
        return ordered

    if cmd_prefix is None:
        cmd_prefix = _find_yt_dlp_cmd()
    if not resolved_stream:
        resolved_stream = (stream_url or "").strip()
        if not resolved_stream and cmd_prefix is not None:
            resolved_stream = _resolve_stream_url(cmd_prefix, video.canonical_url) or ""

    fast_frames: list[ExtractedFrame] = []
    if resolved_stream:
        fast_frames = _extract_from_input(
            ffmpeg_exe,
            resolved_stream,
            missing_targets,
            assets_dir,
            video.video_id,
            timeout_seconds=15,
            max_workers=max_workers,
            frame_width=frame_width,
        )
        for frame in fast_frames:
            frame_map[frame.relative_path] = frame

    still_missing = [
        hint
        for hint in missing_targets
        if f"assets/{video.video_id}/{_frame_filename(hint.timestamp_seconds)}" not in frame_map
    ]

    if still_missing and not fast_frames and cmd_prefix is not None:
        with tempfile.TemporaryDirectory(prefix="yt2md_video_") as tmp:
            tmp_path = Path(tmp)
            out_template = str(tmp_path / "%(id)s.%(ext)s")
            dl_cmd = [
                *cmd_prefix,
                "-f",
                "bestvideo[height<=720][ext=mp4]/best[height<=720]/best",
                "--no-playlist",
                "--no-warnings",
                "-o",
                out_template,
                video.canonical_url,
            ]
            dl_proc = subprocess.run(
                dl_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=300,
                check=False,
            )
            if dl_proc.returncode == 0:
                media_file = _pick_completed_media_file(tmp_path)
                if media_file is not None:
                    fb_frames = _extract_from_input(
                        ffmpeg_exe,
                        str(media_file),
                        still_missing,
                        assets_dir,
                        video.video_id,
                        max_workers=max_workers,
                        frame_width=frame_width,
                    )
                    for frame in fb_frames:
                        frame_map[frame.relative_path] = frame

    if fast_frames or any(
        f"assets/{video.video_id}/{_frame_filename(h.timestamp_seconds)}" in frame_map
        for h in missing_targets
    ):
        _record_frame_width_meta()

    ordered = _order_frames_by_targets(targets, frame_map)
    if dedup:
        return deduplicate_frames(
            ordered,
            out_dir,
            ffmpeg_exe=ffmpeg_exe,
            threshold=dedup_threshold,
            dedup_window=dedup_window,
        )
    return ordered
