from __future__ import annotations

import platform
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RuntimeCheck:
    ok: bool
    details: Mapping[str, str]


def validate_runtime(
    data_root: Path = Path("data"),
    factor_run: Path = Path("data/factor_runs/latest"),
    require_python312: bool = True,
) -> RuntimeCheck:
    version = sys.version_info[:3]
    version_ok = version[:2] == (3, 12) if require_python312 else (3, 10) <= version[:2] < (3, 14)
    details = {
        "python": ".".join(str(x) for x in version),
        "architecture": platform.machine(),
        "data_root": str(data_root),
        "factor_run": str(factor_run),
    }
    ok = version_ok and data_root.is_dir() and factor_run.is_dir()
    return RuntimeCheck(ok=ok, details=details)
