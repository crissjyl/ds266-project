"""Canonical training-row format, jsonl I/O, and validation.

Every processed dataset in data/processed/ is jsonl, one object per line:

    {"messages": [{"role": "user", "content": "..."},
                  {"role": "assistant", "content": "..."}],
     "meta": {...}}                       # optional: source ids, sneakiness, etc.

An optional single system message may come first. After it, turns strictly alternate
user/assistant and the row ends on an assistant turn (the training target).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

ROLES = frozenset({"system", "user", "assistant"})
ROW_KEYS = frozenset({"messages", "meta"})
MESSAGE_KEYS = frozenset({"role", "content"})


class SchemaError(ValueError):
    """A row does not match the canonical messages format."""


def validate_row(row: Any) -> None:
    """Raise SchemaError if `row` is not a valid training row."""
    if not isinstance(row, dict):
        raise SchemaError(f"row must be a JSON object, got {type(row).__name__}")
    if "messages" not in row:
        raise SchemaError("row is missing 'messages'")
    extra = set(row) - ROW_KEYS
    if extra:
        raise SchemaError(f"unexpected row keys: {sorted(extra)}")
    if "meta" in row and not isinstance(row["meta"], dict):
        raise SchemaError("'meta' must be an object")

    messages = row["messages"]
    if not isinstance(messages, list):
        raise SchemaError("'messages' must be a list")
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict) or set(msg) != MESSAGE_KEYS:
            raise SchemaError(f"message {i} must have exactly the keys 'role' and 'content'")
        if msg["role"] not in ROLES:
            raise SchemaError(f"message {i} has unknown role {msg['role']!r}")
        if not isinstance(msg["content"], str) or not msg["content"].strip():
            raise SchemaError(f"message {i} has empty or non-string content")

    turns = messages[1:] if messages and messages[0]["role"] == "system" else messages
    if len(turns) < 2:
        raise SchemaError("need at least one user turn and one assistant turn")
    for i, msg in enumerate(turns):
        expected = "user" if i % 2 == 0 else "assistant"
        if msg["role"] != expected:
            raise SchemaError(
                f"turn {i} has role {msg['role']!r}, expected {expected!r} "
                "(system only first, then alternating user/assistant)"
            )
    if turns[-1]["role"] != "assistant":
        raise SchemaError("last message must be from the assistant")


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield parsed objects from a jsonl file, skipping blank lines."""
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise SchemaError(f"{path}:{lineno}: invalid JSON: {e}") from e


def validate_file(path: str | Path) -> int:
    """Validate every row in a jsonl file. Returns the row count."""
    n = 0
    for n, row in enumerate(read_jsonl(path), start=1):
        try:
            validate_row(row)
        except SchemaError as e:
            raise SchemaError(f"{path}: row {n}: {e}") from e
    return n


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]], validate: bool = True) -> int:
    """Write rows to jsonl, validating each by default. Returns the row count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for n, row in enumerate(rows, start=1):
            if validate:
                try:
                    validate_row(row)
                except SchemaError as e:
                    raise SchemaError(f"row {n}: {e}") from e
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return n
