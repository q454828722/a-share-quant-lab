from __future__ import annotations

import pytest

from adapters.hikyuu.spike.capabilities import CRITICAL_CAPABILITIES, probe_hikyuu

_REPORT = probe_hikyuu()
pytestmark = pytest.mark.skipif(
    not _REPORT.capabilities["import"].supported,
    reason="Hikyuu is unavailable or cannot import; runtime capability probe is optional",
)


def test_hikyuu_spike_emits_machine_readable_critical_matrix() -> None:
    report = probe_hikyuu()
    matrix = report.to_dict()

    assert matrix["adapter"] == "hikyuu"
    assert set(CRITICAL_CAPABILITIES).issubset(matrix["capabilities"])
    assert matrix["implementation_route"] in {"in_memory_hikyuu", "derived_hdf5_sqlite_cache"}


def test_hikyuu_spike_uses_fallback_unless_all_critical_operations_pass() -> None:
    report = probe_hikyuu()
    all_critical_pass = all(report.capabilities[name].supported for name in CRITICAL_CAPABILITIES)

    assert (report.implementation_route == "in_memory_hikyuu") is all_critical_pass
