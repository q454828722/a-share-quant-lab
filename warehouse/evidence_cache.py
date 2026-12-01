"""Disk cache for the verified ``trusted_supplemental_evidence`` rows.

Start-up used to re-hash ~3,800 archived objects and re-validate the active
materialization on every run.  The verified result is now stored under a
fingerprint of the inputs; a later run with the same fingerprint inserts the
stored rows directly.  The cache is strictly best-effort: any problem reading
or writing it silently falls back to the full verification.

Fingerprint = sha256 of canonical JSON holding: the cache format version; the
sha256 of the source files that implement the registration rules (so a rule
change can never be answered from rows computed by older code); the sha256 of
the active manifest bytes; the resolved ``supplemental_actions``
path; ``(resolved path, size, mtime_ns)`` of the evidence manifest, the
materialized parquet and the materialized json; the sha256 of the evidence
manifest bytes (they are read anyway to list the objects); and
``(relative path, size, mtime_ns)`` of every archived object a record refers
to, resolved exactly like the full verification does - below the evidence
manifest's grandparent directory, which is not necessarily the active
manifest's (missing objects are recorded as missing).  Archived object *contents* are
not read: an object whose bytes change while its size and mtime stay the same
is not noticed.  Set ``LOCAL_BACKTEST_NO_CACHE=1`` to force full verification.
"""
from __future__ import annotations

import json
import os
import stat
import tempfile
import warnings
from collections.abc import Mapping, Sequence
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Any

CACHE_FORMAT_VERSION = 1
NO_CACHE_ENV = "LOCAL_BACKTEST_NO_CACHE"
CACHE_DIR_ENV = "LOCAL_BACKTEST_CACHE_DIR"
_ACTIVE_FILE_KEYS = ("evidence_manifest_path", "parquet_path", "json_path")
# Everything that decides which rows are registered lives in these two files.
_RULE_SOURCES = (Path(__file__).with_name("curated.py"), Path(__file__))

EvidenceRow = tuple[str, str, str, date, str]


class EvidenceCache:
    """One cache slot: the file that belongs to a single input fingerprint."""

    def __init__(self, directory: Path, fingerprint: str) -> None:
        self.fingerprint = fingerprint
        self.path = directory / f"trusted-evidence-{fingerprint[:16]}.json"

    def load(self) -> list[EvidenceRow] | None:
        """Stored rows, or ``None`` on a miss or an unusable file."""
        try:
            if not self.path.is_file():
                return None
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if (
                not isinstance(payload, dict)
                or payload.get("cache_format_version") != CACHE_FORMAT_VERSION
                or payload.get("fingerprint") != self.fingerprint
                or not isinstance(payload.get("rows"), list)
            ):
                raise ValueError("unexpected cache layout")
            rows: list[EvidenceRow] = []
            for item in payload["rows"]:
                if not isinstance(item, list) or len(item) != 5 or not all(isinstance(value, str) for value in item):
                    raise ValueError("unexpected cache row")
                rows.append((item[0], item[1], item[2], date.fromisoformat(item[3]), item[4]))
            return rows
        except Exception as error:  # a damaged cache must never stop a run
            _warn(f"ignoring unusable trusted-evidence cache {self.path}: {error}")
            return None

    def store(self, rows: Sequence[EvidenceRow]) -> None:
        """Atomically write ``rows``; failures are reported and ignored."""
        temporary: str | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "cache_format_version": CACHE_FORMAT_VERSION,
                "fingerprint": self.fingerprint,
                "rows": [[digest, tier, security, day.isoformat(), url] for digest, tier, security, day, url in rows],
            }
            handle, temporary = tempfile.mkstemp(dir=self.path.parent, prefix=".trusted-evidence-", suffix=".tmp")
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
            os.replace(temporary, self.path)
            temporary = None
        except Exception as error:
            _warn(f"could not write trusted-evidence cache {self.path}: {error}")
        finally:
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass


def open_active_cache(
    active_path: Path,
    active: Mapping[str, Any],
    supplemental_actions: Path | None,
) -> EvidenceCache | None:
    """Cache slot for an active materialization manifest, or ``None``.

    ``None`` means "run the full verification and do not cache": caching is
    disabled, or the inputs are not in a shape the fingerprint can describe
    (the full verification then raises its own, unchanged, errors).
    """
    if os.environ.get(NO_CACHE_ENV) == "1" or supplemental_actions is None:
        return None
    try:
        root = os.path.realpath(active_path.parent.parent)
        files: list[list[Any]] = []
        for key in _ACTIVE_FILE_KEYS:
            value = active.get(key)
            if not isinstance(value, str) or not value or os.path.isabs(value):
                return None
            target = os.path.realpath(os.path.join(root, value))
            status = os.stat(target)
            files.append([key, target, status.st_size, status.st_mtime_ns])
        evidence_bytes = Path(files[0][1]).read_bytes()
        records = json.loads(evidence_bytes.decode("utf-8")).get("records")
        if not isinstance(records, list):
            return None
        fingerprint = sha256(json.dumps({
            "cache_format_version": CACHE_FORMAT_VERSION,
            "rules_sha256": [sha256(source.read_bytes()).hexdigest() for source in _RULE_SOURCES],
            "active_manifest_sha256": sha256(active_path.read_bytes()).hexdigest(),
            "supplemental_actions": os.path.realpath(supplemental_actions),
            "files": files,
            "evidence_manifest_sha256": sha256(evidence_bytes).hexdigest(),
            # Same root as the full verification: the evidence manifest's
            # grandparent, which differs from ``root`` for a nested manifest.
            "objects": _object_states(os.path.dirname(os.path.dirname(files[0][1])), records),
        }, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        directory = os.environ.get(CACHE_DIR_ENV) or os.path.join(root, "cache")
        return EvidenceCache(Path(directory), fingerprint)
    except Exception:
        return None


def _object_states(root: str, records: Sequence[Any]) -> list[list[Any]]:
    """``[relative path, kind, size, mtime_ns]`` per distinct object; no content reads."""
    relative_paths = sorted({
        record["object_path"]
        for record in records
        if isinstance(record, dict) and isinstance(record.get("object_path"), str)
    })
    states: list[list[Any]] = []
    for relative in relative_paths:
        target = os.path.normpath(os.path.join(root, relative))
        try:
            status = os.lstat(target)
            link: str | None = None
            if stat.S_ISLNK(status.st_mode):
                link = os.path.realpath(target)
                status = os.stat(target)
            states.append([relative, stat.S_IFMT(status.st_mode), status.st_size, status.st_mtime_ns, link])
        except OSError:
            states.append([relative, None, None, None, None])
    return states


def _warn(message: str) -> None:
    try:
        warnings.warn(message, RuntimeWarning, stacklevel=3)
    except Warning:  # warnings configured as errors must not stop a run either
        pass
