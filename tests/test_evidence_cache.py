"""补充公司行为证据登记的磁盘缓存：命中、失效、关闭、损坏、校验失败。"""
from __future__ import annotations

import json
import os
import warnings
from datetime import date
from hashlib import sha256
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import warehouse.curated as curated
import warehouse.evidence_cache as evidence_cache
from warehouse.curated import _insert_trusted_evidence, _register_trusted_supplemental_evidence

BODIES = [b"official-notice-one", b"official-notice-two", b"official-notice-three"]


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def _build(root: Path, evidence_base: str = "") -> tuple[Path, Path]:
    """最小的 active 物化清单：三条成功记录，其中两条指向同一归档对象。

    ``evidence_base`` 非空时证据清单放在 ``<根>/<evidence_base>/manifests/`` 下，
    归档对象随之以 ``<根>/<evidence_base>`` 为根（与 active 清单的根不同）。
    """
    active_root, root = root, root / evidence_base
    records = []
    for index, body in enumerate([*BODIES, BODIES[0]]):
        digest = sha256(body).hexdigest()
        target = root / "raw" / digest[:2] / f"{digest}.pdf"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)
        records.append({
            "event_date": f"2024-0{index + 1}-15", "object_path": str(target.relative_to(root)),
            "object_sha256": digest, "security_id": f"60000{index}.SH",
            "source_tier": "primary" if index % 2 else "secondary", "status": "success",
            "url": f"https://example.invalid/notice/{index}",
        })
    records.append({**records[0], "object_path": "raw/zz/missing.pdf", "url": "https://example.invalid/missing"})
    immutable = {"format_version": 1, "name": "cache-test", "records": records}
    evidence = {**immutable, "manifest_id": sha256(_canonical(immutable)).hexdigest()}
    evidence_path = root / "manifests" / "cache-test.json"
    evidence_path.parent.mkdir(parents=True)
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")

    root = active_root
    parquet_path = root / "materialized" / "corporate_actions" / "cache-test.parquet"
    parquet_path.parent.mkdir(parents=True)
    rows = [{"security_id": "600000.SH", "ex_date": "2024-01-15", "cash_per_share": 0.5}]
    pq.write_table(pa.Table.from_pylist(rows), parquet_path)
    materialized = {"format_version": 1, "evidence_manifest_id": evidence["manifest_id"], "rows": rows}
    output_id = sha256(_canonical(materialized)).hexdigest()
    json_path = parquet_path.with_suffix(".json")
    json_path.write_text(json.dumps({**materialized, "output_id": output_id}), encoding="utf-8")
    active = {
        "format_version": 2,
        "evidence_manifest_id": evidence["manifest_id"],
        "evidence_manifest_path": str(evidence_path.relative_to(root)),
        "evidence_manifest_sha256": sha256(evidence_path.read_bytes()).hexdigest(),
        "parquet_path": str(parquet_path.relative_to(root)),
        "parquet_sha256": sha256(parquet_path.read_bytes()).hexdigest(),
        "json_path": str(json_path.relative_to(root)),
        "json_sha256": sha256(json_path.read_bytes()).hexdigest(),
        "output_id": output_id,
        "row_count": len(rows),
    }
    active_path = root / "manifests" / "active-corporate-actions.json"
    active_path.parent.mkdir(parents=True, exist_ok=True)
    active_path.write_text(json.dumps(active), encoding="utf-8")
    return active_path, parquet_path


def _register(active: Path, parquet: Path) -> list[tuple[object, ...]]:
    connection = duckdb.connect()
    _register_trusted_supplemental_evidence(connection, active, parquet)
    return connection.execute("SELECT * FROM trusted_supplemental_evidence").fetchall()  # 含插入顺序


def _cache_files(root: Path) -> list[Path]:
    return sorted((root / "cache").glob("trusted-evidence-*.json")) if (root / "cache").is_dir() else []


def _object(root: Path, body: bytes) -> Path:
    digest = sha256(body).hexdigest()
    return root / "raw" / digest[:2] / f"{digest}.pdf"


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LOCAL_BACKTEST_NO_CACHE", raising=False)
    monkeypatch.delenv("LOCAL_BACKTEST_CACHE_DIR", raising=False)


def _forbid_full_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("cache hit must not re-run the full verification")

    monkeypatch.setattr(curated, "_validate_active_materialization", fail)


def test_first_run_and_cache_hit_register_the_same_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    active, parquet = _build(tmp_path)
    monkeypatch.setenv("LOCAL_BACKTEST_NO_CACHE", "1")
    uncached = _register(active, parquet)
    monkeypatch.delenv("LOCAL_BACKTEST_NO_CACHE")
    first = _register(active, parquet)
    assert len(_cache_files(tmp_path)) == 1
    _forbid_full_verification(monkeypatch)
    second = _register(active, parquet)
    assert first == second == uncached
    assert len(first) == 4 and {row[1] for row in first} == {"primary", "secondary"}
    assert all(isinstance(row[3], date) for row in first)
    assert not list((tmp_path / "cache").glob("*.tmp"))


def test_changed_archive_object_invalidates_and_is_reverified(tmp_path: Path) -> None:
    active, parquet = _build(tmp_path)
    first = _register(active, parquet)
    target = _object(tmp_path, BODIES[1])
    target.write_bytes(BODIES[1] + b"!")  # 大小变化
    changed = _register(active, parquet)
    assert len(changed) == len(first) - 1  # 被改动的对象不再绑定
    assert len(_cache_files(tmp_path)) == 2
    # 内容改回、只有修改时间不同：指纹不同，重新校验后恢复原结果。
    target.write_bytes(BODIES[1])
    status = target.stat()
    os.utime(target, ns=(status.st_atime_ns, status.st_mtime_ns + 5_000_000_000))
    assert _register(active, parquet) == first
    assert len(_cache_files(tmp_path)) == 3
    # 归档对象被删除也会失效。
    target.unlink()
    assert len(_register(active, parquet)) == len(first) - 1


def test_no_cache_environment_reads_and_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    active, parquet = _build(tmp_path)
    monkeypatch.setenv("LOCAL_BACKTEST_NO_CACHE", "1")
    first = _register(active, parquet)
    assert first and not (tmp_path / "cache").exists()
    monkeypatch.delenv("LOCAL_BACKTEST_NO_CACHE")
    _register(active, parquet)
    cache_file = _cache_files(tmp_path)[0]
    cache_file.write_text(json.dumps({"cache_format_version": 1, "fingerprint": "x", "rows": []}), encoding="utf-8")
    monkeypatch.setenv("LOCAL_BACKTEST_NO_CACHE", "1")
    assert _register(active, parquet) == first  # 不读（哪怕缓存是坏的）


def test_cache_directory_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    active, parquet = _build(tmp_path / "data")
    monkeypatch.setenv("LOCAL_BACKTEST_CACHE_DIR", str(tmp_path / "elsewhere"))
    first = _register(active, parquet)
    assert len(list((tmp_path / "elsewhere").glob("trusted-evidence-*.json"))) == 1
    assert not (tmp_path / "data" / "cache").exists()
    _forbid_full_verification(monkeypatch)
    assert _register(active, parquet) == first


@pytest.mark.parametrize("damage", ["truncated", "not-json", "wrong-layout", "wrong-fingerprint", "bad-row"])
def test_damaged_cache_falls_back_to_full_verification(tmp_path: Path, damage: str) -> None:
    active, parquet = _build(tmp_path)
    first = _register(active, parquet)
    cache_file = _cache_files(tmp_path)[0]
    good = cache_file.read_text(encoding="utf-8")
    payload = json.loads(good)
    if damage == "truncated":
        cache_file.write_text(good[: len(good) // 2], encoding="utf-8")
    elif damage == "not-json":
        cache_file.write_bytes(b"\x00\xff garbage")
    elif damage == "wrong-layout":
        cache_file.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    elif damage == "wrong-fingerprint":
        cache_file.write_text(json.dumps({**payload, "fingerprint": "0" * 64, "rows": []}), encoding="utf-8")
    else:
        cache_file.write_text(json.dumps({**payload, "rows": [["a", "primary", "600000.SH", "not-a-date", "u"]]}), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # 警告被当成错误时也不能中断
        assert _register(active, parquet) == first
    assert json.loads(cache_file.read_text(encoding="utf-8")) == payload  # 重新校验后已修复


def test_unwritable_cache_directory_is_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    active, parquet = _build(tmp_path)
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, not a directory", encoding="utf-8")
    monkeypatch.setenv("LOCAL_BACKTEST_CACHE_DIR", str(blocker / "cache"))
    with pytest.warns(RuntimeWarning, match="could not write trusted-evidence cache"):
        first = _register(active, parquet)
    assert len(first) == 4


def test_failed_validation_writes_no_cache_and_keeps_its_error(tmp_path: Path) -> None:
    active, parquet = _build(tmp_path)
    parquet.write_bytes(b"tampered")
    for _ in range(2):
        with pytest.raises(ValueError, match="active materialized parquet hash mismatch"):
            _register(active, parquet)
    assert not _cache_files(tmp_path)


def test_tampering_after_a_cached_run_is_still_rejected(tmp_path: Path) -> None:
    active, parquet = _build(tmp_path)
    _register(active, parquet)
    payload = json.loads(active.read_text(encoding="utf-8"))
    active.write_text(json.dumps({**payload, "row_count": 7}), encoding="utf-8")
    with pytest.raises(ValueError, match="active row_count does not match materialized json"):
        _register(active, parquet)
    active.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="supplemental_actions does not match active parquet_path"):
        _register(active, tmp_path / "other.parquet")
    assert len(_cache_files(tmp_path)) == 1


def test_direct_records_manifest_is_never_cached(tmp_path: Path) -> None:
    _build(tmp_path)
    connection = duckdb.connect()
    _register_trusted_supplemental_evidence(connection, tmp_path / "manifests" / "cache-test.json")
    assert connection.execute("SELECT count(*) FROM trusted_supplemental_evidence").fetchone() == (4,)
    assert not _cache_files(tmp_path)


def _digest(body: bytes) -> str:
    return sha256(body).hexdigest()


def test_registered_rows_and_their_order_are_exactly_the_expected_ones(tmp_path: Path) -> None:
    """回归：批量插入必须与原 executemany 一样，按排序后的顺序逐行写入同样的值。"""
    active, parquet = _build(tmp_path)
    expected = sorted([
        (_digest(BODIES[0]), "secondary", "600000.SH", date(2024, 1, 15), "https://example.invalid/notice/0"),
        (_digest(BODIES[1]), "primary", "600001.SH", date(2024, 2, 15), "https://example.invalid/notice/1"),
        (_digest(BODIES[2]), "secondary", "600002.SH", date(2024, 3, 15), "https://example.invalid/notice/2"),
        (_digest(BODIES[0]), "primary", "600003.SH", date(2024, 4, 15), "https://example.invalid/notice/3"),
    ])
    assert len({row[0] for row in expected}) == 3 and expected != expected[::-1]
    assert _register(active, parquet) == expected  # 首次（写缓存）
    assert _register(active, parquet) == expected  # 命中缓存
    # 与改动前的逐行 executemany 直接比较（故意给一个未排序的输入顺序）。
    rows = [expected[2], expected[0], expected[3], expected[1]]
    create = (
        "CREATE TEMP TABLE trusted_supplemental_evidence (object_sha256 VARCHAR, source_tier VARCHAR, "
        "evidence_security_id VARCHAR, evidence_event_date DATE, evidence_source_url VARCHAR)"
    )
    bulk, row_by_row = duckdb.connect(), duckdb.connect()
    bulk.execute(create)
    row_by_row.execute(create)
    _insert_trusted_evidence(bulk, rows)
    row_by_row.executemany("INSERT INTO trusted_supplemental_evidence VALUES (?, ?, ?, ?, ?)", rows)
    query = "SELECT *, typeof(evidence_event_date) FROM trusted_supplemental_evidence"
    assert bulk.execute(query).fetchall() == row_by_row.execute(query).fetchall() == [(*row, "DATE") for row in rows]


@pytest.mark.parametrize("failing_scans, expected_calls", [
    (1, ["register:Table", "scan-failed", "unregister", "register:DataFrame", "scan-ok", "unregister"]),
    (2, ["register:Table", "scan-failed", "unregister", "register:DataFrame", "scan-failed", "unregister",
         "executemany"]),
])
def test_bulk_insert_falls_back_when_the_scan_fails_at_execute(failing_scans, expected_calls) -> None:
    """回归（2026-11-18）：调度器容器里 DuckDB 懒加载 pyarrow.dataset 失败，报错发生在
    execute 而不是 register，原来的回退接不住，每日前向在缓存未命中时直接退出。"""
    from warehouse.curated import _insert_trusted_evidence

    class _Connection:  # register 成功、前 N 次批量 INSERT 在 execute 报错，其余透传
        def __init__(self, real, failures):
            self.real, self.failures, self.calls = real, failures, []

        def register(self, name, relation):
            self.calls.append(f"register:{type(relation).__name__}")
            return self.real.register(name, relation)

        def unregister(self, name):
            self.calls.append("unregister")
            return self.real.unregister(name)

        def execute(self, sql, *args):
            if "FROM trusted_supplemental_evidence_rows" in sql and self.failures > 0:
                self.failures -= 1
                self.calls.append("scan-failed")
                raise duckdb.InvalidInputException("Required module 'pyarrow.dataset' failed to import")
            self.calls.append("scan-ok")
            return self.real.execute(sql, *args)

        def executemany(self, sql, rows):
            self.calls.append("executemany")
            return self.real.executemany(sql, rows)

    rows = [
        (_digest(BODIES[2]), "secondary", "600002.SH", date(2024, 3, 15), "https://example.invalid/notice/2"),
        (_digest(BODIES[0]), "primary", "600000.SH", date(2024, 1, 15), "https://example.invalid/notice/0"),
    ]
    real = duckdb.connect()
    real.execute(
        "CREATE TEMP TABLE trusted_supplemental_evidence (object_sha256 VARCHAR, source_tier VARCHAR, "
        "evidence_security_id VARCHAR, evidence_event_date DATE, evidence_source_url VARCHAR)"
    )
    connection = _Connection(real, failing_scans)
    _insert_trusted_evidence(connection, rows)
    assert connection.calls == expected_calls
    query = "SELECT *, typeof(evidence_event_date) FROM trusted_supplemental_evidence"
    assert real.execute(query).fetchall() == [(*row, "DATE") for row in rows]
    with pytest.raises(duckdb.Error):  # 临时视图已注销
        real.execute("SELECT 1 FROM trusted_supplemental_evidence_rows")


@pytest.mark.parametrize("evidence_base", ["", "evidence", "manifests/v7"])
def test_archive_objects_are_tracked_below_the_evidence_manifest_root(tmp_path: Path, evidence_base: str) -> None:
    """回归：归档对象的根是证据清单的上上级，不是 active 清单的上上级。"""
    active, parquet = _build(tmp_path, evidence_base)
    first = _register(active, parquet)
    assert len(first) == 4 and _register(active, parquet) == first
    target = _object(tmp_path / evidence_base, BODIES[1])
    target.write_bytes(BODIES[1] + b" tampered")
    changed = _register(active, parquet)
    assert sorted(row[2] for row in changed) == ["600000.SH", "600002.SH", "600003.SH"]
    _object(tmp_path / evidence_base, BODIES[2]).unlink()
    removed = _register(active, parquet)
    assert sorted(row[2] for row in removed) == ["600000.SH", "600003.SH"]


@pytest.mark.parametrize("target_kind", ["parquet", "parquet-same-size", "json"])
def test_materialized_files_changed_after_a_cached_run_are_rejected(tmp_path: Path, target_kind: str) -> None:
    """回归：缓存成功后改写物化 parquet/json（active 清单不动）不能命中缓存。"""
    active, parquet = _build(tmp_path)
    _register(active, parquet)
    assert len(_cache_files(tmp_path)) == 1
    target = parquet.with_suffix(".json") if target_kind == "json" else parquet
    original = target.read_bytes()
    if target_kind == "parquet-same-size":  # 大小不变，只有内容与修改时间变
        status = target.stat()
        target.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        os.utime(target, ns=(status.st_atime_ns, status.st_mtime_ns + 5_000_000_000))
    else:
        target.write_bytes(original + b" ")
    label = "json" if target_kind == "json" else "parquet"
    with pytest.raises(ValueError, match=f"active materialized {label} hash mismatch"):
        _register(active, parquet)
    assert len(_cache_files(tmp_path)) == 1


def test_changed_registration_rules_do_not_reuse_older_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """回归：登记规则的源码变了，旧代码算出的缓存行不能继续命中。"""
    assert [source.name for source in evidence_cache._RULE_SOURCES] == ["curated.py", "evidence_cache.py"]
    assert all(source.is_file() for source in evidence_cache._RULE_SOURCES)
    rules = tmp_path / "rules.py"
    rules.write_bytes(evidence_cache._RULE_SOURCES[0].read_bytes())
    monkeypatch.setattr(evidence_cache, "_RULE_SOURCES", (rules, evidence_cache._RULE_SOURCES[1]))
    active, parquet = _build(tmp_path / "data")
    first = _register(active, parquet)
    assert _register(active, parquet) == first and len(_cache_files(tmp_path / "data")) == 1
    # 模拟改了取行规则：源码字节变了，规范化函数也换了。
    rules.write_bytes(rules.read_bytes() + b"\n# rule change\n")
    monkeypatch.setattr(curated, "_canonical_security", lambda value: "X-" + value)
    changed = _register(active, parquet)
    assert sorted(row[2] for row in changed) == sorted("X-" + row[2] for row in first)
    assert len(_cache_files(tmp_path / "data")) == 2
    # 规则源码读不到时不缓存、照常全量校验。
    rules.unlink()
    assert _register(active, parquet) == changed
    assert len(_cache_files(tmp_path / "data")) == 2
