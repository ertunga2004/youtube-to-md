"""UTF-8 Markdown knowledge note and cross-video synthesis formatter."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from youtube_to_md.transcript import TranscriptSegment, VideoData

if TYPE_CHECKING:
    from youtube_to_md.analyzer import AnalysisResult
    from youtube_to_md.frames import ExtractedFrame

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "your",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "not",
        "but",
        "you",
        "all",
        "can",
        "her",
        "his",
        "its",
        "our",
        "out",
        "one",
        "two",
        "use",
        "how",
        "why",
        "what",
        "when",
        "where",
        "which",
        "into",
        "more",
        "will",
        "about",
        "than",
        "then",
        "them",
        "they",
        "their",
        "say",
        "said",
        "like",
        "really",
        "just",
        "know",
        "think",
        "going",
        "want",
        "actually",
        "basically",
        "pretty",
        "little",
        "maybe",
        "thing",
        "things",
        "look",
        "make",
        "get",
        "got",
        "see",
        "here",
        "there",
        "some",
        "very",
        "much",
        "even",
        "also",
        "well",
        "good",
        "right",
        "now",
        "way",
        "time",
        "people",
        "need",
        "back",
        "still",
        "because",
        "something",
        "kind",
        "sort",
        "gave",
        "give",
        "take",
        "took",
        "come",
        "came",
        "done",
        "doing",
        "been",
        "being",
        "would",
        "could",
        "should",
        "these",
        "those",
        "while",
        "after",
        "before",
        "through",
        "under",
        "over",
        "between",
        "again",
        "every",
        "many",
        "most",
        "other",
        "such",
        "only",
        "same",
        "yeah",
        "okay",
        "guys",
        "hello",
        "today",
        "video",
        "bir",
        "ve",
        "ile",
        "bu",
        "şu",
        "ama",
        "fakat",
        "veya",
        "ancak",
        "için",
        "icin",
        "olan",
        "gibi",
        "daha",
        "çok",
        "cok",
        "var",
        "yok",
        "ben",
        "sen",
        "biz",
        "siz",
        "onlar",
        "ise",
        "nasıl",
        "neden",
        "niçin",
        "şekilde",
        "sekilde",
        "yani",
        "böyle",
        "boyle",
        "şöyle",
        "soyle",
        "zaman",
        "kadar",
        "sonra",
        "önce",
        "once",
        "şimdi",
        "simdi",
        "burada",
        "orada",
        "aslında",
        "aslinda",
        "mesela",
        "çünkü",
        "cunku",
        "diğer",
        "diger",
        "bunun",
        "bunu",
        "buna",
        "bundan",
        "olarak",
        "olduğu",
        "oldugu",
        "göre",
        "gore",
        "üzere",
        "uzere",
        "tüm",
        "tum",
        "şey",
        "sey",
        "sadece",
        "hem",
        "lakin",
        "bile",
        "tabii",
        "tabi",
        "evet",
        "hayır",
        "hayir",
        "arkadaşlar",
        "arkadaslar",
        "merhaba",
        "bugün",
        "bugun",
        "adım",
        "aklınızdaki",
        "aldım",
        "anda",
        "artık",
        "aynı",
        "bakın",
        "baktığımızda",
        "başka",
        "bence",
        "beraber",
        "biraz",
        "böylece",
        "çalışıyor",
        "dedim",
        "demek",
        "diyorum",
        "doğru",
        "edip",
        "ediyorum",
        "falan",
        "geldi",
        "geliyor",
        "gerek",
        "gerekiyor",
        "gördüğünüz",
        "göstereceğim",
        "güzel",
        "hala",
        "hatta",
        "hemen",
        "herkes",
        "hiçbir",
        "ilgili",
        "işte",
        "iyice",
        "kendi",
        "kesinlikle",
        "kolay",
        "lazım",
        "olacak",
        "oldu",
        "oluyor",
        "olsun",
        "onun",
        "oradan",
        "örneğin",
        "öyle",
        "peki",
        "rağmen",
        "sanki",
        "senin",
        "sonuçta",
        "söyleyeyim",
        "şeyi",
        "şeyler",
        "şunu",
        "tane",
        "tarafında",
        "tek",
        "tekrar",
        "uzun",
        "vardı",
        "verdim",
        "veriyor",
        "yaptım",
        "yapıyor",
        "yeni",
        "yine",
        "zaten",
    }
)


@dataclass(frozen=True)
class FailedVideo:
    """Represents a video that failed during processing."""

    raw_input: str
    video_id: str | None
    error: str


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS or HH:MM:SS."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def timestamp_link(video_id: str, seconds: float) -> str:
    """Return a clickable Markdown timestamp link."""
    secs_int = max(0, int(seconds))
    label = format_timestamp(secs_int)
    return f"[{label}](https://www.youtube.com/watch?v={video_id}&t={secs_int}s)"


_TURKISH_ASCII_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def slugify_ascii(text: str, max_len: int = 48) -> str:
    """Convert text (including Turkish characters) to an ASCII hyphenated slug."""
    transliterated = text.translate(_TURKISH_ASCII_MAP)
    normalized = unicodedata.normalize("NFKD", transliterated).encode("ascii", "ignore").decode("ascii")
    lowered = normalized.lower()
    cleaned = re.sub(r"[^a-z0-9]+", "-", lowered).strip("-")
    if not cleaned:
        return "video"
    return cleaned[:max_len].rstrip("-") or "video"


def note_filename(video: VideoData) -> str:
    """Return deterministic ASCII filename for a video note."""
    return f"{video.video_id}-{slugify_ascii(video.title)}.md"


def _tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase Unicode words (3+ chars), excluding stopwords/digits."""
    return [
        token
        for token in re.findall(r"[^\W\d_]{3,}", text.casefold())
        if token not in _STOPWORDS and not token.isdigit()
    ]


def extract_keywords(videos: list[VideoData], top_n: int = 8) -> list[str]:
    """Extract top recurring keywords across one or more videos."""
    counts: Counter[str] = Counter()
    for video in videos:
        for seg in video.segments:
            counts.update(_tokenize(seg.text))
    return [word for word, _ in counts.most_common(top_n)]


def _concise_claim(text: str, max_len: int = 220) -> str:
    """Return a concise verbatim excerpt of a transcript segment."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


_INTERMISSION_PHRASES = (
    "ara verelim",
    "take a short break",
)


def _is_intermission(text: str) -> bool:
    """Return True if text is a clear intermission announcement."""
    lowered = text.casefold()
    return any(phrase in lowered for phrase in _INTERMISSION_PHRASES)


def _extract_knowledge_sections(
    video: VideoData, max_topics: int = 4, claims_per_topic: int = 2
) -> list[tuple[str, list[TranscriptSegment]]]:
    """Group representative segments across the timeline without inventing claims."""
    candidate_segments = [seg for seg in video.segments if not _is_intermission(seg.text)]
    if not candidate_segments:
        return []

    keywords = extract_keywords([video], top_n=max(max_topics * 6, 24))
    sections: list[tuple[str, list[TranscriptSegment]]] = []
    used_indices: set[int] = set()

    for kw in keywords:
        if len(sections) >= max_topics:
            break
        matched: list[TranscriptSegment] = []
        for idx, seg in enumerate(candidate_segments):
            if idx in used_indices:
                continue
            if kw in _tokenize(seg.text):
                matched.append(seg)
                used_indices.add(idx)
                if len(matched) >= claims_per_topic:
                    break
        if matched:
            sections.append((kw, matched))

    if not sections:
        sample_indices = sorted({0, len(candidate_segments) // 2, len(candidate_segments) - 1})
        sections.append(("Overview", [candidate_segments[i] for i in sample_indices]))

    return sections


_ASSET_IMAGE_RE = re.compile(r"!\[[^\]]*\]\((assets/[^)\s]+)\)")
_PROTECTED_SPAN_RE = re.compile(r"(`+[^`]*`+|\]\([^)]*\)|https?://\S+)")
_TR_COMMA_SPACE_RE = re.compile(r"([A-Za-zÇĞİÖŞÜçğıöşü]),(?=[A-Za-zÇĞİÖŞÜçğıöşü])")
_VAULT_LINK_RE = re.compile(r"\[([^\[\]\n]+)\]\([^)\n]+\)")


def deduplicate_inline_frame_embeds(markdown_body: str) -> str:
    """Remove 2nd+ duplicate inline assets/... image embeds outside fenced code blocks."""
    seen_paths: set[str] = set()
    out_lines: list[str] = []
    in_fence = False

    for line in markdown_body.splitlines():
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            out_lines.append(line)
            continue

        if in_fence:
            out_lines.append(line)
            continue

        matches = list(_ASSET_IMAGE_RE.finditer(line))
        if not matches:
            out_lines.append(line)
            continue

        new_line = line
        dropped_any = False
        for m in reversed(matches):
            asset_path = m.group(1).replace("\\", "/")
            if asset_path in seen_paths:
                new_line = (new_line[: m.start()] + new_line[m.end() :]).strip()
                dropped_any = True
            else:
                seen_paths.add(asset_path)

        if dropped_any and not new_line:
            continue
        out_lines.append(new_line)

    collapsed: list[str] = []
    blank_run = 0
    in_fence = False
    for line in out_lines:
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            blank_run = 0
            collapsed.append(line)
            continue
        if in_fence:
            collapsed.append(line)
            continue
        if not stripped:
            blank_run += 1
            if blank_run <= 1:
                collapsed.append(line)
        else:
            blank_run = 0
            collapsed.append(line)

    return "\n".join(collapsed).strip()


def clean_turkish_prose(markdown_body: str) -> str:
    """Normalize missing space after comma in Turkish prose outside code, backticks, and URLs."""
    out_lines: list[str] = []
    in_fence = False

    for line in markdown_body.splitlines():
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            out_lines.append(line)
            continue

        if in_fence:
            out_lines.append(line)
            continue

        parts = _PROTECTED_SPAN_RE.split(line)
        for idx in range(0, len(parts), 2):
            parts[idx] = _TR_COMMA_SPACE_RE.sub(r"\1, ", parts[idx])
        out_lines.append("".join(parts))

    return "\n".join(out_lines)


def load_vault_concepts(vault_index_path: Path) -> dict[str, str]:
    """Parse Markdown link titles from a vault index into casefolded/ASCII lookup keys."""
    if not vault_index_path.is_file():
        return {}
    try:
        text = vault_index_path.read_text(encoding="utf-8")
    except OSError:
        return {}

    concepts: dict[str, str] = {}
    for raw_title in _VAULT_LINK_RE.findall(text):
        title = raw_title.strip()
        if not title or title.startswith("http"):
            continue
        concepts.setdefault(title.casefold(), title)
        slug = slugify_ascii(title)
        if slug and slug != "video":
            concepts.setdefault(slug, title)
    return concepts


def write_note_atomic(path: Path, content: str) -> None:
    """Write UTF-8 text atomically using a temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(path)


def render_video_note(
    video: VideoData,
    mode: str = "knowledge",
    analysis: "AnalysisResult | None" = None,
    frames: "list[ExtractedFrame] | None" = None,
    vault_preset: str = "none",
    ui_language: str | None = None,
    include_full_transcript: bool = False,
    vault_concepts: dict[str, str] | None = None,
) -> str:
    """Render a single video's structured UTF-8 Markdown note."""
    is_tr = bool(ui_language and ui_language.lower().startswith("tr"))
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    duration_str = (
        format_timestamp(video.duration_seconds)
        if video.duration_seconds > 0.0
        else ("Bilinmiyor" if is_tr else "Unknown")
    )
    semantic_tags = list(analysis.semantic_tags) if analysis and analysis.semantic_tags else []
    keywords = semantic_tags[:6] if semantic_tags else extract_keywords([video], top_n=6)
    safe_title = video.title.replace('"', '\\"')
    safe_channel = video.channel.replace('"', '\\"')

    lines: list[str] = [
        "---",
        f'title: "{safe_title}"',
        f'url: "{video.canonical_url}"',
        f'video_id: "{video.video_id}"',
        f'channel: "{safe_channel}"',
        f'duration: "{duration_str}"',
        f'mode: "{mode}"',
        f'transcript_status: "{video.transcript_status}"',
        f'source_kind: "{video.source_kind}"',
    ]
    if vault_preset in {"obsidian", "bilig"}:
        tag_candidates = ["youtube", mode] + [
            re.sub(r"[^a-z0-9çğıöşü_-]+", "-", kw.lower()).strip("-")
            for kw in keywords[:5]
        ]
        unique_tags = list(dict.fromkeys(t for t in tag_candidates if t))
        lines.append(f"tags: [{', '.join(unique_tags)}]")
    if vault_preset == "bilig":
        lines.append('kind: "source"')
        lines.append('source_type: "youtube"')
        lines.append('visibility: "internal"')
    if analysis and analysis.model_used:
        lines.append(f'llm_model: "{analysis.model_used}"')

    lbl_source = "Kaynak" if is_tr else "Source"
    lbl_channel = "Kanal" if is_tr else "Channel"
    lbl_duration = "Süre" if is_tr else "Duration"
    lbl_status = "Transkript Durumu" if is_tr else "Transcript Status"
    heading_themes = "## Ana Temalar" if is_tr else "## Key Themes"
    heading_chapters = "## Bölümler" if is_tr else "## Chapters"
    heading_analysis = (
        ("## Görsel ve Teknik Analiz" if mode == "visual-code" else "## Kapsamlı Bilgi Analizi")
        if is_tr
        else ("## Visual & Code Analysis" if mode == "visual-code" else "## Multimodal Knowledge Analysis")
    )
    heading_frames = "## Önemli Görsel Kareler" if is_tr else "## Key Visual Frames"

    lines.extend(
        [
            f'generated_at: "{generated_at}"',
            "---",
            "",
            f"# {video.title}",
            "",
            f"- **{lbl_source}:** {video.canonical_url}",
            f"- **{lbl_channel}:** {video.channel}",
            f"- **{lbl_duration}:** {duration_str}",
            f"- **{lbl_status}:** {video.transcript_status} (`{video.source_kind}`)",
            "",
            heading_themes,
            "",
        ]
    )

    if keywords:
        if vault_preset in {"obsidian", "bilig"}:
            if vault_concepts:
                resolved_links = [
                    f"[[{vault_concepts.get(kw.casefold()) or vault_concepts.get(slugify_ascii(kw)) or kw}]]"
                    for kw in keywords
                ]
                lines.append(", ".join(resolved_links))
            else:
                lines.append(", ".join(f"[[{kw}]]" for kw in keywords))
        else:
            lines.append(", ".join(f"`{kw}`" for kw in keywords))
    else:
        lines.append("_Anahtar kavram çıkarılamadı._" if is_tr else "_No recurring keywords extracted._")

    if video.chapters:
        lines.extend(["", heading_chapters, ""])
        for ch in video.chapters:
            ch_link = timestamp_link(video.video_id, ch.start_seconds)
            lines.append(f"- {ch_link} {ch.title}")

    cleaned_analysis_body = ""
    if analysis is not None and analysis.markdown_body:
        cleaned_analysis_body = deduplicate_inline_frame_embeds(analysis.markdown_body)
        if is_tr:
            cleaned_analysis_body = clean_turkish_prose(cleaned_analysis_body)

    if mode == "transcript":
        lines.extend(["", "## Zaman Damgalı Transkript" if is_tr else "## Timestamped Transcript", ""])
        if video.segments:
            for seg in video.segments:
                link = timestamp_link(video.video_id, seg.start_seconds)
                clean_text = " ".join(seg.text.split())
                lines.append(f"- {link} {clean_text}")
        else:
            lines.append("_Transkript segmenti yok._" if is_tr else "_No transcript segments available._")
    elif cleaned_analysis_body:
        lines.extend(["", heading_analysis, "", cleaned_analysis_body])
    else:
        lines.extend(["", "## Bilgi Bölümleri" if is_tr else "## Knowledge Sections", ""])
        sections = _extract_knowledge_sections(video)
        if sections:
            for topic, segs in sections:
                lines.append(f"### Topic: `{topic}`")
                lines.append("")
                for seg in segs:
                    link = timestamp_link(video.video_id, seg.start_seconds)
                    lines.append(f"- {link} {_concise_claim(seg.text)}")
                lines.append("")
        else:
            lines.append("_Transkript segmenti yok._" if is_tr else "_No transcript segments available._")

    remaining_frames = [
        f
        for f in (frames or [])
        if not (cleaned_analysis_body and f.relative_path in cleaned_analysis_body)
    ]
    if remaining_frames:
        lines.extend(["", heading_frames, ""])
        for frame in remaining_frames:
            ts_link = timestamp_link(video.video_id, frame.timestamp_seconds)
            ts_label = format_timestamp(frame.timestamp_seconds)
            lines.append(f"### {ts_link} — {frame.caption}")
            lines.append("")
            lines.append(f"![{ts_label} - {frame.caption}]({frame.relative_path})")
            lines.append("")

    if include_full_transcript and mode != "transcript" and video.segments:
        heading_tx = "## Tam Zaman Damgalı Transkript" if is_tr else "## Full Timestamped Transcript"
        summary_label = (
            f"Tüm konuşma metnini göster ({len(video.segments)} segment)"
            if is_tr
            else f"Show full transcript ({len(video.segments)} segments)"
        )
        lines.extend(["", heading_tx, "", "<details>", f"<summary>{summary_label}</summary>", ""])
        for seg in video.segments:
            link = timestamp_link(video.video_id, seg.start_seconds)
            clean_text = " ".join(seg.text.split())
            lines.append(f"- {link} {clean_text}")
        lines.extend(["", "</details>"])

    lines.append("")
    return "\n".join(lines)


def render_cross_video_note(
    videos: list[VideoData],
    failures: list[FailedVideo],
    note_paths: dict[str, Path],
    gemini_synthesis: str | None = None,
) -> str:
    """Render a cross-video synthesis note with verified multi-video citations."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Map each token -> {video_id: first matching TranscriptSegment}
    topic_evidence: dict[str, dict[str, TranscriptSegment]] = {}
    for video in videos:
        for seg in video.segments:
            for token in set(_tokenize(seg.text)):
                per_video = topic_evidence.setdefault(token, {})
                if video.video_id not in per_video:
                    per_video[video.video_id] = seg

    shared_topics = [
        (topic, ev)
        for topic, ev in sorted(
            topic_evidence.items(),
            key=lambda item: (-len(item[1]), item[0]),
        )
        if len(ev) >= 2
    ][:8]

    individual_topics = [
        (topic, ev)
        for topic, ev in sorted(
            topic_evidence.items(),
            key=lambda item: item[0],
        )
        if len(ev) == 1
    ][:8]

    video_by_id = {v.video_id: v for v in videos}

    lines: list[str] = [
        "---",
        'title: "Cross-Video Knowledge Synthesis"',
        f"processed_count: {len(videos)}",
        f"failed_count: {len(failures)}",
        f'generated_at: "{generated_at}"',
        "---",
        "",
        "# Cross-Video Knowledge Synthesis",
        "",
        f"- **Processed Videos:** {len(videos)}",
        f"- **Failed Videos:** {len(failures)}",
        "",
    ]

    if len(videos) == 1:
        lines.extend(
            [
                "> [!NOTE] Limited coverage: only 1 video succeeded; cross-video shared topics require at least 2 distinct videos.",
                "",
            ]
        )

    if gemini_synthesis:
        lines.extend(["## Semantic Cross-Video Synthesis", "", gemini_synthesis, ""])

    lines.extend(["## Shared Topics", ""])
    if len(videos) < 2:
        lines.append("_Insufficient evidence: fewer than 2 videos succeeded._")
    elif shared_topics:
        for topic, ev in shared_topics:
            lines.append(f"### `{topic}`")
            lines.append("")
            for vid, seg in ev.items():
                v = video_by_id[vid]
                rel_name = note_paths[vid].name
                ts = timestamp_link(vid, seg.start_seconds)
                lines.append(f'- [{v.title}]({rel_name}) — {ts} "{_concise_claim(seg.text, 140)}"')
            lines.append("")
    else:
        lines.append("_Insufficient evidence: no shared topic appeared in at least two distinct videos._")

    lines.extend(["", "## Individual Topics", ""])
    if individual_topics:
        for topic, ev in individual_topics:
            vid, seg = next(iter(ev.items()))
            v = video_by_id[vid]
            rel_name = note_paths[vid].name
            ts = timestamp_link(vid, seg.start_seconds)
            lines.append(
                f'- `{topic}` — [{v.title}]({rel_name}) {ts} "{_concise_claim(seg.text, 120)}"'
            )
    else:
        lines.append("_No individual topics extracted._")

    lines.extend(["", "## Processed Videos", ""])
    if videos:
        for video in videos:
            rel_name = note_paths[video.video_id].name
            first_ts = (
                timestamp_link(video.video_id, video.segments[0].start_seconds)
                if video.segments
                else "[00:00]"
            )
            dur = (
                format_timestamp(video.duration_seconds)
                if video.duration_seconds > 0.0
                else "Unknown"
            )
            lines.append(
                f"- [{video.title}]({rel_name}) — {video.channel} "
                f"({dur}) · Start: {first_ts}"
            )
    else:
        lines.append("_No videos were successfully processed._")

    if failures:
        lines.extend(["", "## Failed Videos", ""])
        for fail in failures:
            vid_label = fail.video_id or "unknown"
            lines.append(f"- `{fail.raw_input}` (id: `{vid_label}`): {fail.error}")

    lines.append("")
    return "\n".join(lines)
