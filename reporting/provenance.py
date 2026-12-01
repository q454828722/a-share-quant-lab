"""Content-based engine identity, independent of artifact names and wall time."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

ENGINE_CONTRACT = "audited-engine-v3"
ROOT = Path(__file__).resolve().parents[1]
MODULES = ("contracts", "strategy_core", "adapters", "orchestration", "warehouse",
           "reporting", "cli", "strategies", "portfolio")


def engine_provenance(root: Path = ROOT) -> dict[str, Any]:
    files = sorted(p for name in MODULES for p in (root / name).rglob("*.py"))
    files += [p for p in (root / "uv.lock", root / "pyproject.toml") if p.is_file()]
    records = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    payload: dict[str, Any] = {"contract": ENGINE_CONTRACT, "files": records}
    payload["code_sha256"] = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    for key, args in (("git_commit", ["rev-parse", "HEAD"]), ("git_status", ["status", "--porcelain"])):
        result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)
        payload[key] = result.stdout.strip() if result.returncode == 0 else "unavailable"
    return payload


def logical_run_id(snapshot_id: str, config_id: str, code_sha256: str) -> str:
    return hashlib.sha256(f"{ENGINE_CONTRACT}:{snapshot_id}:{config_id}:{code_sha256}".encode()).hexdigest()
