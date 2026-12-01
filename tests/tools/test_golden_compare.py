"""tools.golden_compare 的单元测试（全部用 tmp_path 构造的小型假产物）。"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from tools import golden_compare
from tools.golden_compare import main

EQUITY = pd.DataFrame(
    {
        "cash": [100.0, 100.0, 90.0],
        "date": ["2020-01-02", "2020-01-03", "2020-01-06"],
        "equity": [1000.0, 1010.0, 1020.0],
        "receivable_value": [0, 0, 0],
        "tax_liability": [0.0, 0.0, 0.0],
        "tax_paid": [0.0, 0.0, 0.0],
    }
)
FILLS = pd.DataFrame(
    {
        "commission": [5.0, 5.0],
        "order_id": ["p1-00-A.SH-buy", "p1-01-B.SH-buy"],
        "price": [10.0, 20.0],
        "security": ['{"code": "A.SH"}', '{"code": "B.SH"}'],
        "shares": [100, 200],
        "side": ["buy", "buy"],
    }
)
ORDERS = FILLS[["order_id", "security", "side"]].copy()
REJECTIONS = pd.DataFrame({"detail": [""], "order": ["{}"], "reason": ["no_bar"]})
KIND_AB = "frozenset({<CorporateActionKind.CASH_DIVIDEND: 'cash_dividend'>, <CorporateActionKind.BONUS_ISSUE: 'bonus_issue'>})"
KIND_BA = "frozenset({<CorporateActionKind.BONUS_ISSUE: 'bonus_issue'>, <CorporateActionKind.CASH_DIVIDEND: 'cash_dividend'>})"
CORP = pd.DataFrame({"action_id": ["sca_1"], "cash_dividend": [1.5], "kinds": [KIND_AB]})
METRICS: dict[str, Any] = {"sharpe": 1.0, "cagr": 0.1}
METADATA: dict[str, Any] = {
    "artifact_status": "success",
    "attempt_id": "u1",
    "benchmark_return_kind": "price",
    "config_id": "c1",
    "runtime_config_id": "rc1",
    "logical_run_id": "l1",
    "engine_provenance": {"code_sha256": "x"},
    "excess_return_kind": "diff",
    "input_manifest": {"created_at": "t1", "snapshot_id": "snap"},
    "research_assumptions": {"tax": "flat"},
    "run_mode": "personal_research",
    "runtime_diagnostics": [{"date": "2020-01-02", "kind": "stale"}],
    "trading_days": 3,
    "valuation_policy": "zero_after_timeout",
}
CONFIG: dict[str, Any] = {"start": "2020-01-01", "params": {"n": 10}}


def _targets(*items: tuple[str, int], price: float = 10.0, score: float = 0.5) -> str:
    return json.dumps(
        [
            {
                "security": {"code": c},
                "rank": i,
                "signal_shares": n,
                "executable_shares": n,
                "reference_price": price,
                "score": score,
            }
            for i, (c, n) in enumerate(items, 1)
        ]
    )


def make_plans(**over: Any) -> pd.DataFrame:
    base = {
        "asof_date": ["2019-12-31", "2020-01-31"],
        "diagnostics": ['{"budget": 1}', '{"budget": 2}'],
        "keep_existing": ["False", "False"],
        "plan_id": ["p1", "p2"],
        "signal_date": ["2020-01-02", "2020-02-03"],
        "targets": [_targets(("A.SH", 100), ("B.SH", 200)), _targets(("A.SH", 100))],
        "valid_candidate_count": ["10", "11"],
    }
    base.update(over)
    return pd.DataFrame(base)


def make_run(
    root: Path,
    *,
    equity: pd.DataFrame = EQUITY,
    fills: pd.DataFrame | str = FILLS,
    corp: pd.DataFrame = CORP,
    plans: pd.DataFrame | None = None,
    metrics: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    config: dict[str, Any] | None = CONFIG,
) -> Path:
    root.mkdir(parents=True)
    equity.to_csv(root / "equity.csv", index=False)
    if isinstance(fills, str):  # 原样写入（用来造“零行表只有 \r\n”）
        (root / "fills.csv").write_bytes(fills.encode())
    else:
        fills.to_csv(root / "fills.csv", index=False)
    ORDERS.to_csv(root / "orders.csv", index=False)
    REJECTIONS.to_csv(root / "rejections.csv", index=False)
    corp.to_csv(root / "corporate_action_applications.csv", index=False)
    (make_plans() if plans is None else plans).to_csv(root / "plans.csv", index=False)
    (root / "metrics.json").write_text(json.dumps(METRICS if metrics is None else metrics))
    (root / "metadata.json").write_text(json.dumps(METADATA if metadata is None else metadata))
    if config is not None:
        (root / "config.json").write_text(json.dumps(config))
    return root


def pair(tmp_path: Path, **b_kwargs: Any) -> tuple[Path, Path]:
    return make_run(tmp_path / "a"), make_run(tmp_path / "b", **b_kwargs)


def run(a: Path, b: Path, *extra: str) -> int:
    return main([str(a), str(b), *extra])


def meta_with(**over: Any) -> dict[str, Any]:
    m = copy.deepcopy(METADATA)
    m.update(over)
    return m


def test_identical(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a, b = pair(tmp_path)
    assert run(a, b) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "IDENTICAL"


def test_equity_diff_reports_date(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    eq = EQUITY.copy()
    eq.loc[1, "equity"] += 0.01
    a, b = pair(tmp_path, equity=eq)
    out_json = tmp_path / "r.json"
    assert run(a, b, "--json", str(out_json)) == 1
    assert "DIFFERENT: equity" in capsys.readouterr().out
    res = json.loads(out_json.read_text())
    assert res["sections"]["equity"]["columns"]["equity"]["max_abs_date"] == "2020-01-03"
    assert res["verdict"] == "DIFFERENT"


def test_fewer_fill(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a, b = pair(tmp_path, fills=FILLS.iloc[:1])
    assert run(a, b) == 1
    out = capsys.readouterr().out
    assert "DIFFERENT: fills" in out
    assert "差=-1" in out


def test_only_run_id_columns_differ(tmp_path: Path) -> None:
    a = make_run(tmp_path / "a", fills=FILLS.assign(run_id="aaa", attempt_id="u1"))
    b = make_run(tmp_path / "b", fills=FILLS.assign(run_id="bbb", attempt_id="u2"))
    assert run(a, b) == 0


def test_plan_target_shares_differ(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plans = make_plans(targets=[_targets(("A.SH", 100), ("B.SH", 200)), _targets(("A.SH", 300))])
    a, b = pair(tmp_path, plans=plans)
    assert run(a, b) == 1
    out = capsys.readouterr().out
    assert "DIFFERENT: plans" in out
    assert "2020-02-03" in out


@pytest.mark.parametrize(
    "over",
    [
        {"targets": [_targets(("A.SH", 100), ("B.SH", 200), price=11.0), _targets(("A.SH", 100))]},
        {"targets": [_targets(("A.SH", 100), ("B.SH", 200), score=0.6), _targets(("A.SH", 100))]},
        {"targets": [_targets(("B.SH", 200), ("A.SH", 100)), _targets(("A.SH", 100))]},
        {"diagnostics": ['{"budget": 9}', '{"budget": 2}']},
        {"valid_candidate_count": ["10", "12"]},
        {"keep_existing": ["True", "False"]},
        {"asof_date": ["2019-12-30", "2020-01-31"]},
    ],
    ids=["price", "score", "order_rank", "diagnostics", "candidates", "keep", "asof"],
)
def test_plans_any_cell_difference(tmp_path: Path, over: dict[str, Any]) -> None:
    a, b = pair(tmp_path, plans=make_plans(**over))
    assert run(a, b) == 1


def test_plans_duplicate_key_and_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dup_key = pd.concat([make_plans(), make_plans().iloc[:1]], ignore_index=True)
    a = make_run(tmp_path / "a", plans=dup_key)
    b = make_run(tmp_path / "b", plans=dup_key)
    assert run(a, b) == 1
    assert "duplicate_keys_a" in capsys.readouterr().out
    dup_code = make_plans(targets=[_targets(("A.SH", 100), ("A.SH", 100)), _targets(("A.SH", 100))])
    a = make_run(tmp_path / "c", plans=dup_code)
    b = make_run(tmp_path / "d", plans=dup_code)
    assert run(a, b) == 1
    assert "duplicate_codes_a" in capsys.readouterr().out


def test_atol_relaxes(tmp_path: Path) -> None:
    eq = EQUITY.copy()
    eq.loc[1, "equity"] += 0.01
    a, b = pair(tmp_path, equity=eq)
    assert run(a, b) == 1
    assert run(a, b, "--atol", "0.05") == 0


def test_atol_does_not_relax_integer_columns(tmp_path: Path) -> None:
    fills = FILLS.copy()
    fills.loc[0, "shares"] = 101
    a, b = pair(tmp_path, fills=fills)
    assert run(a, b, "--atol", "5") == 1


@pytest.mark.parametrize("bad", ["-1", "nan", "inf"])
def test_atol_invalid(tmp_path: Path, bad: str) -> None:
    a, b = pair(tmp_path)
    assert run(a, b, f"--atol={bad}") == 2


def test_parent_dir_auto_enter(tmp_path: Path) -> None:
    make_run(tmp_path / "A" / "r")
    make_run(tmp_path / "B" / "r")
    assert main([str(tmp_path / "A"), str(tmp_path / "B")]) == 0


def test_two_subdirs_is_input_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    make_run(tmp_path / "A" / "r1")
    make_run(tmp_path / "A" / "r2")
    make_run(tmp_path / "B" / "r")
    assert main([str(tmp_path / "A"), str(tmp_path / "B")]) == 2
    err = capsys.readouterr().err
    assert "r1" in err and "r2" in err


def test_missing_file_exit_2(tmp_path: Path) -> None:
    a, b = pair(tmp_path)
    (b / "fills.csv").unlink()
    assert run(a, b) == 2


def test_missing_metadata_exit_2(tmp_path: Path) -> None:
    a, b = pair(tmp_path)
    (b / "metadata.json").unlink()
    assert run(a, b) == 2


@pytest.mark.parametrize("empty", ["\r\n", ""], ids=["crlf", "zero_bytes"])
def test_zero_row_tables(tmp_path: Path, empty: str) -> None:
    a = make_run(tmp_path / "a", fills=empty)
    b = make_run(tmp_path / "b", fills=empty)
    assert run(a, b) == 0
    c = make_run(tmp_path / "c")
    assert run(a, c) == 1
    assert run(c, a) == 1


def test_unexpected_exception_exit_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = pair(tmp_path)

    def boom(*_: Any, **__: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(golden_compare, "compare_runs", boom)
    assert run(a, b) == 2
    assert "boom" in capsys.readouterr().err


def test_kinds_order_is_ignored_but_content_is_not(tmp_path: Path) -> None:
    a = make_run(tmp_path / "a")
    b = make_run(tmp_path / "b", corp=CORP.assign(kinds=KIND_BA))
    assert run(a, b) == 0
    c = make_run(
        tmp_path / "c",
        corp=CORP.assign(kinds="frozenset({<CorporateActionKind.CASH_DIVIDEND: 'cash_dividend'>})"),
    )
    assert run(a, c) == 1


def test_kinds_unparseable_falls_back_to_string(tmp_path: Path) -> None:
    a = make_run(tmp_path / "a", corp=CORP.assign(kinds="garbage1"))
    b = make_run(tmp_path / "b", corp=CORP.assign(kinds="garbage2"))
    assert run(a, b) == 1
    c = make_run(tmp_path / "c", corp=CORP.assign(kinds="garbage1"))
    assert run(a, c) == 0


@pytest.mark.parametrize(
    "key,val",
    [
        ("runtime_diagnostics", []),
        ("trading_days", 4),
        ("research_assumptions", {"tax": "none"}),
        ("valuation_policy", "other"),
        ("run_mode", "x"),
        ("benchmark_return_kind", "total"),
        ("excess_return_kind", "alpha"),
        ("artifact_status", "failed"),
    ],
)
def test_metadata_strict_keys(tmp_path: Path, key: str, val: Any) -> None:
    a, b = pair(tmp_path, metadata=meta_with(**{key: val}))
    assert run(a, b) == 1


def test_metadata_ignored_and_info_keys(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    md = meta_with(
        attempt_id="u2",
        engine_provenance={"code_sha256": "y"},
        config_id="c2",
        runtime_config_id="rc2",
        logical_run_id="l2",
    )
    md["input_manifest"] = {"created_at": "t2", "snapshot_id": "snap"}
    a, b = pair(tmp_path, metadata=md, config={"start": "2020-01-01", "params": {"n": 20}})
    assert run(a, b) == 0
    out = capsys.readouterr().out
    assert "config_id: 不同" in out
    assert "config.json params.n" in out


def test_snapshot_id_differs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    md = meta_with()
    md["input_manifest"] = {"created_at": "t1", "snapshot_id": "other"}
    a, b = pair(tmp_path, metadata=md)
    assert run(a, b) == 1
    out = capsys.readouterr().out
    assert "输入数据不同，本次对照没有意义" in out
    assert "DIFFERENT: metadata" in out


def test_equity_duplicate_dates(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    eq = pd.concat([EQUITY, EQUITY.iloc[:1]], ignore_index=True)
    a = make_run(tmp_path / "a", equity=eq)
    b = make_run(tmp_path / "b", equity=eq)
    assert run(a, b) == 1
    assert "重复日期" in capsys.readouterr().out


def test_equity_non_numeric_falls_back_to_string(tmp_path: Path) -> None:
    a = make_run(tmp_path / "a", equity=EQUITY.assign(note=["x", "y", "z"]))
    b = make_run(tmp_path / "b", equity=EQUITY.assign(note=["x", "y", "z"]))
    assert run(a, b) == 0
    c = make_run(tmp_path / "c", equity=EQUITY.assign(note=["x", "Y", "z"]))
    assert run(a, c, "--atol", "1") == 1


def test_metrics_nan_both_sides_equal(tmp_path: Path) -> None:
    m = {"sharpe": float("nan"), "cagr": 0.1}
    a = make_run(tmp_path / "a", metrics=m)
    b = make_run(tmp_path / "b", metrics=m)
    assert run(a, b) == 0
    c = make_run(tmp_path / "c", metrics={"sharpe": 1.0, "cagr": 0.1})
    assert run(a, c) == 1


def test_metrics_missing_key(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a, b = pair(tmp_path, metrics={"sharpe": 1.0})
    assert run(a, b) == 1
    assert "DIFFERENT: metrics" in capsys.readouterr().out


def test_columns_differ(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a, b = pair(tmp_path, fills=FILLS.assign(extra_col="x"))
    assert run(a, b) == 1
    assert "仅B有 ['extra_col']" in capsys.readouterr().out


def test_row_order_swapped(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a, b = pair(tmp_path, fills=FILLS.iloc[::-1].reset_index(drop=True))
    assert run(a, b) == 1
    assert "仅顺序不同" in capsys.readouterr().out


def test_same_directory_warns(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = make_run(tmp_path / "a")
    assert run(a, a) == 0
    assert "警告" in capsys.readouterr().out
