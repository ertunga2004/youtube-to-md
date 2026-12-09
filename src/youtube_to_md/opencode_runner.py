"""Process-isolated OpenCode CLI runner pinned to NVIDIA NIM endpoints."""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import threading
import time
from pathlib import Path
from uuid import uuid4

DEFAULT_VLM_MODEL = "nvidia/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
DEFAULT_SYNTH_MODEL = "nvidia/nvidia/nemotron-3-ultra-550b-a55b"
_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
_MAX_CLI_PROMPT_CHARS = 8000

_TRANSIENT_MARKERS = (
    "429",
    "rate limit",
    "rate_limit",
    "too many requests",
    "502",
    "503",
    "504",
    "timeout",
    "timed out",
    "connection",
    "empty or incomplete",
    "temporarily unavailable",
    "service unavailable",
)


class _SecurityViolationError(RuntimeError):
    """Non-retryable error raised on unexpected tool events or policy violations."""


def find_opencode_executable() -> str | None:
    """Locate the native OpenCode executable without invoking shell wrappers."""
    candidates: list[Path] = []
    launcher = shutil.which("opencode")
    if launcher:
        launcher_path = Path(launcher)
        if launcher_path.suffix.lower() not in (".cmd", ".bat", ".ps1"):
            candidates.append(launcher_path)
        candidates.append(
            launcher_path.parent / "node_modules/@opencode/cli/bin/opencode.exe"
        )
    appdata = os.environ.get("APPDATA", "")
    if appdata:
        candidates.append(
            Path(appdata) / "npm/node_modules/@opencode/cli/bin/opencode.exe"
        )

    for candidate in candidates:
        try:
            if candidate.is_file():
                return str(candidate.resolve())
        except OSError:
            continue
    return None


def is_opencode_available() -> bool:
    """Return True if a native OpenCode executable is present on this machine."""
    return find_opencode_executable() is not None


def _build_isolated_env() -> dict[str, str]:
    """Return a subprocess environment pinned to NVIDIA NIM with tools/plugins disabled."""
    config = {
        "provider": {
            "nvidia": {
                "options": {
                    "baseURL": _NVIDIA_BASE_URL,
                }
            }
        },
        "permissions": [{"action": "*", "resource": "*", "effect": "deny"}],
        "policies": [
            {"action": action, "resource": "*", "effect": "deny"}
            for action in ("mcp.use", "plugin.use", "skill.use")
        ],
    }
    env = os.environ.copy()
    env.update(
        {
            "OPENCODE_CONFIG_CONTENT": json.dumps(config),
            "OPENCODE_DISABLE_PROJECT_CONFIG": "1",
            "OPENCODE_DISABLE_CLAUDE_CODE": "1",
            "OPENCODE_DISABLE_AUTOUPDATE": "1",
            "OPENCODE_DISABLE_LSP_DOWNLOAD": "1",
            "OPENCODE_PURE": "1",
        }
    )
    return env


def _parse_opencode_json_output(stdout: str, returncode: int, stderr: str = "") -> str:
    """Parse JSONL events from OpenCode stdout and return combined text output."""
    if returncode != 0:
        snippet = " ".join((stderr or "").strip().split())[:240]
        if not snippet and stdout:
            snippet = " ".join(stdout.strip().splitlines()[-1].split())[:240]
        if snippet:
            raise RuntimeError(f"OpenCode CLI exited with code {returncode}: {snippet}")
        raise RuntimeError(f"OpenCode CLI exited with code {returncode}.")

    events: list[dict] = []
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            ev = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(ev, dict):
            events.append(ev)

    if any(ev.get("type") == "error" for ev in events):
        err_ev = next(ev for ev in events if ev.get("type") == "error")
        err_detail = err_ev.get("error") or err_ev.get("message") or "unknown error"
        raise RuntimeError(f"OpenCode returned an error event: {err_detail}")

    if any(
        ev.get("type") == "tool_use"
        or (isinstance(ev.get("part"), dict) and ev["part"].get("type") == "tool")
        for ev in events
    ):
        raise _SecurityViolationError(
            "Unexpected tool event in context-only OpenCode execution."
        )

    texts = [
        str(ev.get("part", {}).get("text", ""))
        for ev in events
        if ev.get("type") == "text" and isinstance(ev.get("part"), dict)
    ]
    finish_parts = [
        ev.get("part", {})
        for ev in events
        if ev.get("type") == "step_finish" and isinstance(ev.get("part"), dict)
    ]
    combined = "\n".join(t for t in texts if t).strip()
    if not combined or not finish_parts or finish_parts[-1].get("reason") != "stop":
        raise RuntimeError("OpenCode response is empty or incomplete.")
    return combined


def _is_transient_error(exc: Exception) -> bool:
    """Return True if an exception represents a retryable transient failure."""
    if isinstance(exc, _SecurityViolationError):
        return False
    if isinstance(exc, subprocess.TimeoutExpired):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return any(marker in msg for marker in _TRANSIENT_MARKERS)
    return False


def run_opencode_prompt(
    prompt: str,
    model: str,
    cwd: Path,
    files: list[Path] | None = None,
    timeout: int = 300,
    max_retries: int = 3,
    backoff_base: float = 2.0,
) -> str:
    """Execute a context-only prompt on OpenCode using an nvidia/* model with transient retries."""
    cleaned_model = model.strip()
    if not cleaned_model.startswith("nvidia/") or not cleaned_model[len("nvidia/") :].strip():
        raise ValueError(
            f"Only nvidia/<model-id> models are permitted in OpenCode runner; got {model!r}"
        )
    if not prompt.strip():
        raise ValueError("Prompt must not be empty.")
    if timeout <= 0:
        raise ValueError("Timeout must be positive.")

    exe = find_opencode_executable()
    if exe is None:
        raise RuntimeError("Native OpenCode executable not found on this host.")

    cwd_resolved = cwd.resolve()
    cwd_resolved.mkdir(parents=True, exist_ok=True)

    argv: list[str] = [
        exe,
        "run",
        "--standalone",
        "--archived",
        "--format",
        "json",
        "--model",
        cleaned_model,
    ]

    for file_path in files or []:
        resolved_file = file_path.resolve()
        if not resolved_file.is_file():
            continue
        try:
            file_arg = str(resolved_file.relative_to(cwd_resolved))
        except ValueError:
            file_arg = str(resolved_file)
        argv.extend(["--file", file_arg])

    prompt_file_path: Path | None = None
    env = _build_isolated_env()
    retries = max(0, max_retries)

    try:
        if len(prompt) <= _MAX_CLI_PROMPT_CHARS:
            argv.append(prompt)
        else:
            prompt_file_path = cwd_resolved / (
                f".yt2md_prompt_{os.getpid()}_{threading.get_ident()}_{uuid4().hex[:8]}.md"
            )
            prompt_file_path.write_text(prompt, encoding="utf-8")
            argv.extend(["--file", prompt_file_path.name])
            argv.append(
                "Follow all instructions, formatting rules, and source context in the "
                "attached prompt file verbatim and produce the final output directly."
            )

        for attempt in range(retries + 1):
            try:
                proc = subprocess.run(
                    argv,
                    cwd=str(cwd_resolved),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=timeout,
                    check=False,
                )
                return _parse_opencode_json_output(
                    proc.stdout, proc.returncode, stderr=proc.stderr
                )
            except Exception as exc:
                if attempt >= retries or not _is_transient_error(exc):
                    raise
                delay = min(30.0, backoff_base ** attempt) + random.uniform(0.0, 0.25)
                time.sleep(delay)
    finally:
        if prompt_file_path is not None:
            prompt_file_path.unlink(missing_ok=True)

    raise RuntimeError("OpenCode invocation failed after retries.")
