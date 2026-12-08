"""Video frame extraction, SponsorBlock avoidance, and dHash deduplication."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from youtube_to_md.analyzer import KeyframeHint
from youtube_to_md.metadata import SponsorSegment, _find_yt_dlp_cmd
from youtube_to_md.transcript import VideoData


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
        if any(hamming_distance(frame_hash, prev_hash) <= threshold for prev_hash in kept_hashes):
            continue
        kept.append(frame)
        kept_hashes.append(frame_hash)
    return kept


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
) -> list[KeyframeHint]:
    """Choose up to max_frames settled timestamps across the video, avoiding SponsorBlock spans."""
    sponsors = list(sponsor_segments or [])
    duration = video.duration_seconds
    if duration <= 0.0 and video.segments:
        last = video.segments[-1]
        duration = last.start_seconds + last.duration_seconds

    if hints:
        if not sponsors:
            return hints[:max_frames]
        adjusted_hints: list[KeyframeHint] = []
        for hint in hints:
            adj = _adjust_timestamp_for_sponsors(hint.timestamp_seconds, sponsors, duration)
            if adj is not None:
                adjusted_hints.append(KeyframeHint(timestamp_seconds=adj, caption=hint.caption))
            if len(adjusted_hints) >= max_frames:
                break
        return adjusted_hints

    if video.chapters:
        chapters = video.chapters
        if len(chapters) > max_frames:
            indices = sorted(
                {
                    round(i * (len(chapters) - 1) / max(1, max_frames - 1))
                    for i in range(max_frames)
                }
            )
            selected = [chapters[idx] for idx in indices]
        else:
            selected = list(chapters)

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
            settled = round(max(0.0, settled), 1)
            adj = _adjust_timestamp_for_sponsors(
                settled,
                sponsors,
                duration,
                chapter_end=ch.end_seconds if ch.end_seconds > ch.start_seconds else None,
            )
            if adj is not None:
                keyframes.append(KeyframeHint(timestamp_seconds=adj, caption=ch.title))
        return keyframes

    if duration <= 0.0:
        adj0 = _adjust_timestamp_for_sponsors(0.0, sponsors, duration)
        return (
            [KeyframeHint(timestamp_seconds=adj0, caption="Opening frame")]
            if adj0 is not None
            else []
        )

    count = min(max_frames, 8)
    step = duration / (count + 1)
    result: list[KeyframeHint] = []
    for i in range(count):
        ts = round(step * (i + 1), 1)
        adj = _adjust_timestamp_for_sponsors(ts, sponsors, duration)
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
) -> ExtractedFrame | None:
    """Extract a single PNG frame via ffmpeg -ss with bounded per-frame retry."""
    fname = _frame_filename(hint.timestamp_seconds)
    dest = assets_dir / fname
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
        "scale='min(1280,iw)':-2",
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
) -> list[ExtractedFrame]:
    """Extract PNG frames at key timestamps via cache/stream-seek, with download fallback and dedup."""
    effective_sponsors = (
        sponsor_segments
        if sponsor_segments is not None
        else getattr(video, "sponsor_segments", None)
    )
    targets = select_target_keyframes(
        video,
        hints=hints,
        max_frames=max_frames,
        sponsor_segments=effective_sponsors,
    )
    if not targets:
        return []

    assets_dir = out_dir / "assets" / video.video_id
    assets_dir.mkdir(parents=True, exist_ok=True)

    frame_map: dict[str, ExtractedFrame] = {}
    missing_targets: list[KeyframeHint] = []
    for hint in targets:
        fname = _frame_filename(hint.timestamp_seconds)
        dest = assets_dir / fname
        rel = f"assets/{video.video_id}/{fname}"
        if not force and dest.is_file() and dest.stat().st_size > 0:
            frame_map[rel] = ExtractedFrame(
                timestamp_seconds=hint.timestamp_seconds,
                caption=hint.caption,
                relative_path=rel,
            )
        else:
            missing_targets.append(hint)

    ffmpeg_exe = shutil.which("ffmpeg")
    if not missing_targets:
        ordered = _order_frames_by_targets(targets, frame_map)
        return (
            deduplicate_frames(ordered, out_dir, ffmpeg_exe=ffmpeg_exe, threshold=dedup_threshold)
            if dedup
            else ordered
        )

    if not ffmpeg_exe:
        ordered = _order_frames_by_targets(targets, frame_map)
        return ordered

    cmd_prefix = _find_yt_dlp_cmd()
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
                video_files = [p for p in tmp_path.iterdir() if p.is_file()]
                if video_files:
                    fb_frames = _extract_from_input(
                        ffmpeg_exe,
                        str(video_files[0]),
                        still_missing,
                        assets_dir,
                        video.video_id,
                        max_workers=max_workers,
                    )
                    for frame in fb_frames:
                        frame_map[frame.relative_path] = frame

    ordered = _order_frames_by_targets(targets, frame_map)
    if dedup:
        return deduplicate_frames(
            ordered,
            out_dir,
            ffmpeg_exe=ffmpeg_exe,
            threshold=dedup_threshold,
        )
    return ordered
