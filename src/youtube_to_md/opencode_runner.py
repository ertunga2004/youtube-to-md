"""Process-isolated OpenCode CLI runner pinned to NVIDIA NIM endpoints."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

DEFAULT_VLM_MODEL = "nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_SYNTH_MODEL = "nvidia/nvidia/nemotron-3-ultra-550b-a55b"
_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"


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


def _parse_opencode_json_output(stdout: str, returncode: int) -> str:
    """Parse JSONL events from OpenCode stdout and return combined text output."""
    if returncode != 0:
        raise RuntimeError(
            f"OpenCode CLI exited with code {returncode}."
        )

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
        raise RuntimeError("Unexpected tool event in context-only OpenCode execution.")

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


def run_opencode_prompt(
    prompt: str,
    model: str,
    cwd: Path,
    files: list[Path] | None = None,
    timeout: int = 300,
) -> str:
    """Execute a context-only prompt on OpenCode using an nvidia/* model."""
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

    argv.append(prompt)

    env = _build_isolated_env()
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
    return _parse_opencode_json_output(proc.stdout, proc.returncode)
