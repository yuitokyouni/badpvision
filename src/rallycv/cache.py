"""Content-hash cache and stage manifests (SPEC 3.3)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

WORK_ROOT = Path("data/work")
DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


def sha256_file(path: Path | str, nbytes: int | None = None) -> str:
    """Return hex digest of file contents (optionally truncated to nbytes)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    return digest if nbytes is None else digest[:nbytes]


def video_hash(path: Path | str) -> str:
    """sha256 of video file contents, first 12 hex digits."""
    return sha256_file(path, 12)


def config_hash(config: dict[str, Any]) -> str:
    """Normalized JSON sha256 of a stage config dict, first 8 hex digits."""
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]


def stage_dir(video_hash_str: str, stage: str, cfg_hash: str) -> Path:
    return WORK_ROOT / video_hash_str / stage / cfg_hash


def git_describe() -> str:
    try:
        out = subprocess.check_output(
            ["git", "describe", "--always", "--dirty"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def write_manifest(
    out_dir: Path,
    *,
    input_hashes: dict[str, str],
    config: dict[str, Any],
    config_hash_str: str,
    dep_config_hashes: dict[str, str] | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "input_hashes": input_hashes,
        "git": git_describe(),
        "config": config,
        "config_hash": config_hash_str,
        "dep_config_hashes": dep_config_hashes or {},
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def cache_hit(out_dir: Path, force: bool = False) -> bool:
    """True if stage output exists and should be reused."""
    if force:
        return False
    return (out_dir / "manifest.json").is_file()


def load_default_config(path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load configs/default.yaml with a minimal YAML subset parser (stdlib only)."""
    text = Path(path).read_text(encoding="utf-8")
    return _parse_simple_yaml(text)


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Parse the subset used by configs/default.yaml (no PyYAML dependency).

    Supports top-level keys with flow mappings/lists that may span lines
    (as in SPEC §6), e.g. ``shuttle: { weights: "...", conf_thr: 0.5 }``.
    """
    # Strip comments, then join so multi-line flow values become one stream.
    cleaned_lines: list[str] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if line.strip():
            cleaned_lines.append(line)
    blob = "\n".join(cleaned_lines)

    root: dict[str, Any] = {}
    i = 0
    n = len(blob)
    while i < n:
        while i < n and blob[i] in " \t\n":
            i += 1
        if i >= n:
            break
        # Read top-level key up to first ':' at depth 0.
        key_chars: list[str] = []
        while i < n and blob[i] != ":":
            key_chars.append(blob[i])
            i += 1
        if i >= n:
            raise ValueError("unexpected EOF while reading yaml key")
        key = "".join(key_chars).strip()
        i += 1  # skip ':'
        while i < n and blob[i] in " \t":
            i += 1
        if i >= n or blob[i] == "\n":
            root[key] = {}
            continue
        # Read value: if flow collection, consume until balanced; else to EOL.
        if blob[i] in "{[":
            start = i
            depth = 0
            in_str: str | None = None
            while i < n:
                ch = blob[i]
                if in_str:
                    if ch == "\\" and i + 1 < n:
                        i += 2
                        continue
                    if ch == in_str:
                        in_str = None
                    i += 1
                    continue
                if ch in ("'", '"'):
                    in_str = ch
                elif ch in "{[":
                    depth += 1
                elif ch in "}]":
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
            root[key] = _parse_flow_value(blob[start:i].replace("\n", " "))
        else:
            start = i
            while i < n and blob[i] != "\n":
                i += 1
            root[key] = _parse_flow_value(blob[start:i].strip())
    return root


def _parse_flow_value(s: str) -> Any:
    s = s.strip()
    if s.startswith("{") and s.endswith("}"):
        return _parse_flow_map(s[1:-1])
    if s.startswith("[") and s.endswith("]"):
        return _parse_flow_list(s[1:-1])
    return _parse_scalar(s)


def _parse_flow_map(inner: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for part in _split_top_level(inner):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"invalid map entry: {part!r}")
        k, v = part.split(":", 1)
        result[k.strip()] = _parse_flow_value(v.strip())
    return result


def _parse_flow_list(inner: str) -> list[Any]:
    parts = _split_top_level(inner)
    return [_parse_flow_value(p.strip()) for p in parts if p.strip()]


def _split_top_level(s: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_str: str | None = None
    i = 0
    while i < len(s):
        ch = s[i]
        if in_str:
            buf.append(ch)
            if ch == "\\" and i + 1 < len(s):
                buf.append(s[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ("'", '"'):
            in_str = ch
            buf.append(ch)
        elif ch in "{[":
            depth += 1
            buf.append(ch)
        elif ch in "}]":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    if buf:
        parts.append("".join(buf))
    return parts


def _parse_scalar(s: str) -> Any:
    s = s.strip()
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low == "null" or low == "~":
        return None
    try:
        if "." in s or "e" in low:
            return float(s)
        return int(s)
    except ValueError:
        return s
