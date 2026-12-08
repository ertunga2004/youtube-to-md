"""Video frame extraction via yt-dlp + ffmpeg for visual Markdown notes."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from youtube_to_md.analyzer import KeyframeHint
from youtube_to_md.metadata import _find_yt_dlp_cmd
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


def select_target_keyframes(
    video: VideoData,
    hints: list[KeyframeHint] | None = None,
    max_frames: int = 10,
) -> list[KeyframeHint]:
    """Choose up to max_frames settled timestamps across the full video timeline."""
    if hints:
        return hints[:max_frames]

    duration = video.duration_seconds
    if duration <= 0.0 and video.segments:
        last = video.segments[-1]
        duration = last.start_seconds + last.duration_seconds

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
            keyframes.append(KeyframeHint(timestamp_seconds=round(max(0.0, settled), 1), caption=ch.title))
        return keyframes

    if duration <= 0.0:
        return [KeyframeHint(timestamp_seconds=0.0, caption="Opening frame")]

    count = min(max_frames, 8)
    step = duration / (count + 1)
    return [
        KeyframeHint(timestamp_seconds=round(step * (i + 1), 1), caption=f"Key moment {i + 1}")
        for i in range(count)
    ]


def _extract_from_input(
    ffmpeg_exe: str,
    input_source: str,
    targets: list[KeyframeHint],
    assets_dir: Path,
    video_id: str,
    timeout_seconds: int = 60,
) -> list[ExtractedFrame]:
    """Run ffmpeg -ss for each target timestamp against a local file or stream URL."""
    extracted: list[ExtractedFrame] = []
    for hint in targets:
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
            "-q:v",
            "2",
            str(dest),
        ]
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
            if input_source.startswith("http"):
                return []
            continue
        if ff_proc.returncode == 0 and dest.exists() and dest.stat().st_size > 0:
            rel = f"assets/{video_id}/{fname}"
            extracted.append(
                ExtractedFrame(
                    timestamp_seconds=hint.timestamp_seconds,
                    caption=hint.caption,
                    relative_path=rel,
                )
            )
    return extracted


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


def extract_video_frames(
    video: VideoData,
    out_dir: Path,
    hints: list[KeyframeHint] | None = None,
    max_frames: int = 10,
) -> list[ExtractedFrame]:
    """Extract PNG frames at key timestamps via fast stream-seek, falling back to download."""
    ffmpeg_exe = shutil.which("ffmpeg")
    cmd_prefix = _find_yt_dlp_cmd()
    if not ffmpeg_exe or cmd_prefix is None:
        return []

    targets = select_target_keyframes(video, hints=hints, max_frames=max_frames)
    if not targets:
        return []

    assets_dir = out_dir / "assets" / video.video_id
    assets_dir.mkdir(parents=True, exist_ok=True)

    # Fast path: seek directly on remote stream URL without downloading the entire video.
    stream_url = _resolve_stream_url(cmd_prefix, video.canonical_url)
    if stream_url:
        fast_frames = _extract_from_input(
            ffmpeg_exe, stream_url, targets, assets_dir, video.video_id, timeout_seconds=15
        )
        if fast_frames:
            return fast_frames

    # Fallback path: download video temporarily and extract frames locally.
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
        if dl_proc.returncode != 0:
            return []

        video_files = [p for p in tmp_path.iterdir() if p.is_file()]
        if not video_files:
            return []
        return _extract_from_input(
            ffmpeg_exe, str(video_files[0]), targets, assets_dir, video.video_id
        )
