"""File-system tools for an LLM resume assistant.

Every tool returns plain JSON-serialisable data (``dict`` or ``list``) and never
raises: failures come back as ``{"success": False, "error": "..."}`` so the LLM
can read the problem and decide what to do next.

Sandbox
-------
All paths are resolved relative to a root directory and must stay inside it,
so a model (or a user prompt) cannot read or overwrite arbitrary files such as
``../../.ssh/id_rsa``. The root defaults to the current working directory and
can be changed with the ``FS_TOOLS_ROOT`` environment variable.
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path

from docx import Document
from pypdf import PdfReader

SUPPORTED_READ_EXTENSIONS = {".pdf", ".txt", ".docx", ".md"}
MAX_WRITE_BYTES = 1_000_000  # refuse to write anything over ~1 MB
CONTEXT_CHARS = 80  # characters of surrounding text returned per search match


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _root() -> Path:
    return Path(os.environ.get("FS_TOOLS_ROOT", os.getcwd())).resolve()


def _safe_path(path: str) -> Path:
    """Resolve ``path`` against the sandbox root; reject anything outside it."""
    root = _root()
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    if resolved != root and root not in resolved.parents:
        raise PermissionError(f"Access outside the allowed folder is not permitted: {path}")
    return resolved


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(_root()))
    except ValueError:
        return str(path)


def _metadata(path: Path) -> dict:
    stat = path.stat()
    return {
        "name": path.name,
        "path": _relative(path),
        "extension": path.suffix.lower(),
        "size_bytes": stat.st_size,
        "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
    }


def _extract_text(path: Path) -> tuple[str, dict]:
    """Return (text, extra_metadata) for a supported file type."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages), {"pages": len(reader.pages)}
    if ext == ".docx":
        doc = Document(str(path))
        paragraphs = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                paragraphs.append(" | ".join(cell.text for cell in row.cells))
        return "\n".join(paragraphs), {"paragraphs": len(doc.paragraphs)}
    # .txt / .md
    return path.read_text(encoding="utf-8", errors="replace"), {}


def _error(message: str, **extra) -> dict:
    return {"success": False, "error": message, **extra}


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
def read_file(filepath: str) -> dict:
    """Read a resume file (PDF, TXT, DOCX) and return its text plus metadata.

    Returns:
        ``{"success": True, "content": str, "metadata": {...}}`` on success,
        ``{"success": False, "error": str}`` on failure.
    """
    try:
        path = _safe_path(filepath)
        if not path.exists():
            return _error(f"File not found: {filepath}")
        if not path.is_file():
            return _error(f"Not a file: {filepath}")
        if path.suffix.lower() not in SUPPORTED_READ_EXTENSIONS:
            return _error(
                f"Unsupported file type '{path.suffix}'. "
                f"Supported: {', '.join(sorted(SUPPORTED_READ_EXTENSIONS))}"
            )

        text, extra = _extract_text(path)
        text = text.strip()
        metadata = {
            **_metadata(path),
            **extra,
            "characters": len(text),
            "words": len(text.split()),
        }
        if not text:
            return {
                "success": True,
                "content": "",
                "metadata": metadata,
                "warning": "No extractable text (the file may be empty or a scanned image).",
            }
        return {"success": True, "content": text, "metadata": metadata}
    except PermissionError as exc:
        return _error(str(exc))
    except Exception as exc:  # corrupt PDF/DOCX, decoding issues, etc.
        return _error(f"Could not read {filepath}: {type(exc).__name__}: {exc}")


def list_files(directory: str, extension: str | None = None) -> list:
    """List files in ``directory``, optionally filtered by ``extension``.

    ``extension`` may be given with or without the dot (``"pdf"`` or ``".pdf"``).
    Each item has ``name``, ``path``, ``extension``, ``size_bytes`` and ``modified``.
    On failure a single-item list ``[{"success": False, "error": ...}]`` is returned
    so the return type stays a list.
    """
    try:
        folder = _safe_path(directory)
        if not folder.exists():
            return [_error(f"Directory not found: {directory}")]
        if not folder.is_dir():
            return [_error(f"Not a directory: {directory}")]

        wanted = None
        if extension:
            wanted = extension.lower() if extension.startswith(".") else f".{extension.lower()}"

        files = [
            _metadata(entry)
            for entry in sorted(folder.iterdir())
            if entry.is_file()
            and not entry.name.startswith(".")
            and (wanted is None or entry.suffix.lower() == wanted)
        ]
        return files
    except PermissionError as exc:
        return [_error(str(exc))]
    except Exception as exc:
        return [_error(f"Could not list {directory}: {type(exc).__name__}: {exc}")]


def write_file(filepath: str, content: str) -> dict:
    """Write ``content`` to ``filepath`` as UTF-8 text, creating parent folders.

    Returns ``{"success": True, "path": str, "bytes_written": int, "overwritten": bool}``
    or ``{"success": False, "error": str}``.
    """
    try:
        if not isinstance(content, str):
            return _error("content must be a string")
        data = content.encode("utf-8")
        if len(data) > MAX_WRITE_BYTES:
            return _error(f"Content too large ({len(data)} bytes; limit {MAX_WRITE_BYTES}).")

        path = _safe_path(filepath)
        if path.exists() and path.is_dir():
            return _error(f"Path is a directory: {filepath}")

        overwritten = path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return {
            "success": True,
            "path": _relative(path),
            "bytes_written": len(data),
            "overwritten": overwritten,
        }
    except PermissionError as exc:
        return _error(str(exc))
    except Exception as exc:
        return _error(f"Could not write {filepath}: {type(exc).__name__}: {exc}")


def search_in_file(filepath: str, keyword: str) -> dict:
    """Case-insensitive search for ``keyword`` in a file's text.

    Returns ``{"success": True, "file": str, "keyword": str, "match_count": int,
    "matches": [{"line": int, "position": int, "context": str}, ...]}``.
    ``context`` is the surrounding text with the match marked as ``**match**``.
    """
    if not keyword or not keyword.strip():
        return _error("keyword must not be empty")

    result = read_file(filepath)
    if not result["success"]:
        return result

    text = result["content"]
    pattern = re.compile(re.escape(keyword.strip()), re.IGNORECASE)
    matches = []
    for m in pattern.finditer(text):
        start, end = m.start(), m.end()
        before = text[max(0, start - CONTEXT_CHARS):start]
        after = text[end:end + CONTEXT_CHARS]
        context = f"{before}**{m.group(0)}**{after}".replace("\n", " ")
        matches.append({
            "line": text.count("\n", 0, start) + 1,
            "position": start,
            "context": ("..." if start > CONTEXT_CHARS else "") + context
                       + ("..." if end + CONTEXT_CHARS < len(text) else ""),
        })

    return {
        "success": True,
        "file": result["metadata"]["path"],
        "keyword": keyword,
        "match_count": len(matches),
        "matches": matches,
    }


# Registry used by the LLM layer to dispatch tool calls by name.
TOOLS = {
    "read_file": read_file,
    "list_files": list_files,
    "write_file": write_file,
    "search_in_file": search_in_file,
}
