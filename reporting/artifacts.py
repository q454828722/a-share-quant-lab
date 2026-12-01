"""Run-artifact publishing and JSON conversion (moved verbatim from the runner).

``jsonable`` intentionally differs from ``reporting.output._jsonable`` (key handling); do not merge.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from datetime import date, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from contracts.models import SecurityId


def publish(artifact_dir: Path | None, status: str, run_id: str, payload: Mapping[str, Any]) -> None:
    directory = artifact_dir
    if directory is None:
        return
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{run_id}.{status}.json"
    with NamedTemporaryFile("w", encoding="utf-8", dir=directory, prefix=f".{run_id}.", suffix=".tmp", delete=False) as stream:
        json.dump(payload, stream, sort_keys=True, separators=(",", ":"), default=jsonable)
        stream.flush()
        os.fsync(stream.fileno())
        temp_name = stream.name
    os.replace(temp_name, target)


def jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: jsonable(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key.code if isinstance(key, SecurityId) else key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(item) for item in value]
    if hasattr(value, "value"):
        return value.value
    return value
