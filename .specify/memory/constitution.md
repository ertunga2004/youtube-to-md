# youtube-to-md Constitution

## Core Principles

### I. Deterministic-First, Grounded Output
Every video note starts with deterministic metadata and transcript extraction (`youtube-transcript-api` / `markitdown[youtube-transcription]`) when available. Multimodal LLM analysis (Gemini) is an additive/fallback layer, never a replacement for verifiable transcript grounding.

### II. CLI-First & Offline-Testable
All core functionality is exposed via a clean Python CLI (`yt2md`) using standard text I/O, UTF-8 Markdown output, and explicit exit codes. Every pipeline stage must be testable offline via deterministic local fixtures without network or API credentials.

### III. Explicit Uncertainty & No Speculative Limits
Unverified network/provider behavior, model IDs, and quota limits must never be hardcoded as facts. Any optional provider integration must be isolated behind an adapter interface and configured explicitly.

### IV. Partial-Failure Resilience
Multi-video runs must never abort the entire batch on a single video failure. Failed videos are recorded explicitly in the run summary and cross-video note while successful videos still produce complete notes.

### V. Spec Kit & Windows Launcher Discipline
All features follow Spec Kit (`spec.md`, `plan.md`, `tasks.md`, `PROOF_STATUS.md`). User-facing execution on Windows provides ASCII double-click `.cmd` launchers in `baslaticilar/`.

**Version**: 1.0.0 | **Ratified**: 2026-12-05 | **Last Amended**: 2026-12-05
