"""比较两次回测的产物目录是否一致（重构前后“净值逐日一致”的对照工具）。

只打印对照结果，不是运行前检查，不接入任何流程。

用法：python -m tools.golden_compare A B [--atol 0.0] [--json 输出路径]
退出码：0 相同；1 不同；2 输入有问题或出现未预料的异常（与“不同”的 1 区分）。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# 逐笔比较时忽略的“每次运行都会变”的标识列。
# 判断依据：实际查看 baseline-20261009-v2 与 baseline-20261009 的各 CSV 表头，
# 其中没有 run_id / attempt_id 列（attempt_id 只在 metadata.json 里，每次运行随机 uuid）；
# order_id 形如 plan-20150105-20141231-00-601799.SH-buy、action_id 形如 sca_<内容哈希>，
# 由计划日期/证券/内容确定性生成，两次运行相同，属于业务内容，因此不忽略。
# 这里仍把 run_id / attempt_id 列为忽略项，作为防御：若某次产物的 CSV 带上运行标识，不应判为不同。
IGNORED_ID_COLUMNS: tuple[str, ...] = ("run_id", "attempt_id")

# “集合文本列”：单元格是 str(frozenset({...})) 的文本，例如
# frozenset({<CorporateActionKind.CASH_DIVIDEND: 'cash_dividend'>, <CorporateActionKind.BONUS_ISSUE: 'bonus_issue'>})
# （见 corporate_action_applications.csv 的 kinds 列）。frozenset 的迭代顺序随进程哈希种子变化，
# 同一份代码跑两次文本也会不同，所以比较前先把成员排序。解析失败就退回原字符串比较。
SET_TEXT_COLUMNS: tuple[str, ...] = ("kinds",)

# metadata.json 严格比较的键（不同即 DIFFERENT）。
STRICT_METADATA_KEYS: tuple[str, ...] = (
    "runtime_diagnostics",
    "trading_days",
    "research_assumptions",
    "valuation_policy",
    "run_mode",
    "benchmark_return_kind",
    "excess_return_kind",
    "artifact_status",
)
# 只提示不影响结论的键：重构时可能合理变化（配置序列化/哈希口径变动）。
INFO_METADATA_KEYS: tuple[str, ...] = ("config_id", "runtime_config_id", "logical_run_id")
# 忽略：attempt_id（随机 uuid）、engine_provenance（代码哈希，重构必变）、
# input_manifest.created_at（时间戳）。input_manifest 只看 snapshot_id。

EQUITY_KEY = "date"
ROW_TABLES: tuple[tuple[str, str], ...] = (
    ("fills", "fills.csv"),
    ("orders", "orders.csv"),
    ("rejections", "rejections.csv"),
    ("corporate_actions", "corporate_action_applications.csv"),
)
MAX_EXAMPLES = 5
_INT_RE = re.compile(r"-?\d+")
_FROZENSET_RE = re.compile(r"frozenset\((?:\{(.*)\})?\)", re.DOTALL)
_ELEMENT_RE = re.compile(r"<[^<>]*>")


class InputError(Exception):
    """输入有问题（找不到、有歧义、缺文件、非法参数）。"""


def resolve_run_dir(path: Path) -> Path:
    """A/B 可以是产物目录本身，或其上一层（其下恰好一个含 equity.csv 的子目录）。"""
    if not path.is_dir():
        raise InputError(f"不是目录: {path}")
    if (path / "equity.csv").is_file():
        return path
    subs = sorted(p for p in path.iterdir() if p.is_dir() and (p / "equity.csv").is_file())
    if len(subs) == 1:
        return subs[0]
    if not subs:
        raise InputError(f"目录下没有含 equity.csv 的产物: {path}")
    names = ", ".join(p.name for p in subs)
    raise InputError(f"目录下有多个产物子目录，请指定其一: {path} -> {names}")


def read_table(run_dir: Path, name: str) -> pd.DataFrame:
    """读 CSV（全按字符串）。零行表引擎只写 "\\r\\n"（或 0 字节），按 0 行 0 列的空表处理。"""
    f = run_dir / name
    if not f.is_file():
        raise InputError(f"缺少文件: {f}")
    try:
        return pd.read_csv(f, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _load_json(path: Path) -> Any:
    if not path.is_file():
        raise InputError(f"缺少文件: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise InputError(f"JSON 无法解析: {path}: {exc}") from exc


def _to_float(x: str) -> float | None:
    try:
        return float(x)
    except ValueError:
        return None


def normalize_cell(col: str, cell: str) -> str:
    """集合文本列把成员排序后再比；解析失败退回原字符串。"""
    if col not in SET_TEXT_COLUMNS:
        return cell
    m = _FROZENSET_RE.fullmatch(cell.strip())
    if m is None:
        return cell
    inner = m.group(1) or ""
    elements = _ELEMENT_RE.findall(inner)
    if ", ".join(elements) != inner:  # 无法完整还原 -> 不冒险，退回原文
        return cell
    return "frozenset:" + "|".join(sorted(elements))


def _cells_equal(a: str, b: str, atol: float) -> bool:
    if a == b:
        return True
    if _INT_RE.fullmatch(a) and _INT_RE.fullmatch(b):
        return False  # 整数型（股数、笔数类）不受 atol 放宽
    fa, fb = _to_float(a), _to_float(b)
    if fa is None or fb is None:
        return False
    if fa == fb:
        return True
    return atol > 0 and abs(fa - fb) <= atol


def compare_equity(a: pd.DataFrame, b: pd.DataFrame, atol: float) -> dict[str, Any]:
    res: dict[str, Any] = {
        "rows_a": len(a),
        "rows_b": len(b),
        "rows_equal": len(a) == len(b),
        "dates_equal": False,
        "dates_only_a": [],
        "dates_only_b": [],
        "duplicate_dates_a": [],
        "duplicate_dates_b": [],
        "columns_only_a": [],
        "columns_only_b": [],
        "columns": {},
    }
    if EQUITY_KEY not in a.columns or EQUITY_KEY not in b.columns:
        both_empty = a.empty and b.empty and not len(a.columns) and not len(b.columns)
        res["dates_equal"] = both_empty
        res["identical"] = both_empty
        res["note"] = f"缺少 {EQUITY_KEY} 列或表为空"
        return res
    dates_a, dates_b = set(a[EQUITY_KEY]), set(b[EQUITY_KEY])
    res["dates_equal"] = dates_a == dates_b
    res["dates_only_a"] = sorted(dates_a - dates_b)[:MAX_EXAMPLES]
    res["dates_only_b"] = sorted(dates_b - dates_a)[:MAX_EXAMPLES]
    res["duplicate_dates_a"] = sorted(set(a.loc[a[EQUITY_KEY].duplicated(), EQUITY_KEY]))
    res["duplicate_dates_b"] = sorted(set(b.loc[b[EQUITY_KEY].duplicated(), EQUITY_KEY]))
    ok = (
        res["rows_equal"]
        and res["dates_equal"]
        and not res["duplicate_dates_a"]
        and not res["duplicate_dates_b"]
    )
    common = sorted(dates_a & dates_b)
    # 重复日期已经判 DIFFERENT 并列出；其余数值比较取每个日期的第一行。
    aa = a.loc[~a[EQUITY_KEY].duplicated()].set_index(EQUITY_KEY).loc[common]
    bb = b.loc[~b[EQUITY_KEY].duplicated()].set_index(EQUITY_KEY).loc[common]
    res["columns_only_a"] = [c for c in aa.columns if c not in bb.columns]
    res["columns_only_b"] = [c for c in bb.columns if c not in aa.columns]
    if res["columns_only_a"] or res["columns_only_b"]:
        ok = False
    for col in [c for c in aa.columns if c in bb.columns]:
        sa = aa[col].to_numpy(dtype=str)
        sb = bb[col].to_numpy(dtype=str)
        va = pd.to_numeric(aa[col], errors="coerce").to_numpy(dtype=float)
        vb = pd.to_numeric(bb[col], errors="coerce").to_numpy(dtype=float)
        na, nb = np.isnan(va), np.isnan(vb)
        with np.errstate(invalid="ignore"):
            diff = np.abs(va - vb)
        diff = np.where(na ^ nb, math.inf, diff)
        # 两侧都转不成数值：退回字符串比较
        diff = np.where(na & nb, np.where(sa != sb, math.inf, 0.0), diff)
        info: dict[str, Any] = {"max_abs_diff": 0.0, "max_abs_date": None}
        if len(diff):
            idx = int(np.argmax(diff))
            info["max_abs_diff"] = float(diff[idx])
            info["max_abs_date"] = common[idx]
            if col == "equity":
                den = np.abs(va)
                valid = den > 0
                if valid.any():
                    rel = diff[valid] / den[valid]
                    dates_den = [d for d, m in zip(common, valid, strict=True) if m]
                    ridx = int(np.argmax(rel))
                    info["max_rel_diff"] = float(rel[ridx])
                    info["max_rel_date"] = dates_den[ridx]
            if info["max_abs_diff"] > atol:
                ok = False
        res["columns"][col] = info
    res["identical"] = bool(ok)
    return res


def compare_rows(a: pd.DataFrame, b: pd.DataFrame, atol: float) -> dict[str, Any]:
    """逐格严格比较两张表（按行位置）。"""
    res: dict[str, Any] = {
        "rows_a": len(a),
        "rows_b": len(b),
        "count_diff": len(b) - len(a),
        "columns_only_a": [],
        "columns_only_b": [],
        "order_only": False,
    }
    cols_a = [c for c in a.columns if c not in IGNORED_ID_COLUMNS]
    cols_b = [c for c in b.columns if c not in IGNORED_ID_COLUMNS]
    # 零行零列的空表（引擎写出的 "\r\n"）没有表头，不拿“列集合不同”说事，只比行数。
    a_blank = len(a) == 0 and len(a.columns) == 0
    b_blank = len(b) == 0 and len(b.columns) == 0
    if not (a_blank or b_blank):
        res["columns_only_a"] = [c for c in cols_a if c not in cols_b]
        res["columns_only_b"] = [c for c in cols_b if c not in cols_a]
    cols = [c for c in cols_a if c in cols_b]
    col_ok = not res["columns_only_a"] and not res["columns_only_b"]

    def rows_of(df: pd.DataFrame) -> list[tuple[str, ...]]:
        if not cols or not len(df):
            return [() for _ in range(len(df))]
        sub = df[cols]
        return [
            tuple(normalize_cell(c, v) for c, v in zip(cols, r, strict=True))
            for r in sub.itertuples(index=False, name=None)
        ]

    ra, rb = rows_of(a), rows_of(b)
    examples: list[dict[str, Any]] = []
    if len(ra) == len(rb):
        n_diff = 0
        for i, (x, y) in enumerate(zip(ra, rb, strict=True)):
            bad = [c for c, u, v in zip(cols, x, y, strict=True) if not _cells_equal(u, v, atol)]
            if bad:
                n_diff += 1
                if len(examples) < MAX_EXAMPLES:
                    examples.append(
                        {
                            "row": i,
                            "columns": bad,
                            "a": dict(zip(cols, x, strict=True)),
                            "b": dict(zip(cols, y, strict=True)),
                        }
                    )
        res["diff_rows"] = n_diff
        res["order_only"] = bool(n_diff and Counter(ra) == Counter(rb))
        res["identical"] = col_ok and n_diff == 0
    else:
        ca, cb = Counter(ra), Counter(rb)
        only_a = list((ca - cb).elements())[:MAX_EXAMPLES]
        only_b = list((cb - ca).elements())[:MAX_EXAMPLES]
        examples = [{"only_in": "A", "row": dict(zip(cols, r, strict=True))} for r in only_a] + [
            {"only_in": "B", "row": dict(zip(cols, r, strict=True))} for r in only_b
        ]
        res["identical"] = False
    res["examples"] = examples
    return res


def _plan_targets(raw: str) -> list[tuple[str, int, int]] | str:
    """解析 targets；顺序保留。解析失败返回原文，交给逐格比较判定。"""
    try:
        out: list[tuple[str, int, int]] = []
        for t in json.loads(raw) if raw else []:
            sec = t["security"]
            code = sec["code"] if isinstance(sec, dict) else str(sec)
            out.append((code, int(t.get("signal_shares", 0)), int(t.get("executable_shares", 0))))
        return out
    except (ValueError, KeyError, TypeError):
        return raw


def _load_plans(df: pd.DataFrame) -> tuple[dict[tuple[str, str], Any], list[str], list[str]]:
    """按 (signal_date, plan_id) 汇总；返回 (计划, 重复的键, 计划内重复代码)。"""
    plans: dict[tuple[str, str], Any] = {}
    dup_keys: list[str] = []
    dup_codes: list[str] = []
    if "signal_date" not in df.columns or "plan_id" not in df.columns:
        return plans, dup_keys, dup_codes
    for r in df.to_dict("records"):
        key = (r["signal_date"], r["plan_id"])
        if key in plans:
            dup_keys.append(f"{key[0]} {key[1]}")
            continue  # 不覆盖
        tg = _plan_targets(r.get("targets", ""))
        if isinstance(tg, list):
            seen = Counter(c for c, _, _ in tg)
            dup_codes += [f"{key[0]} {key[1]} {c}" for c, n in seen.items() if n > 1]
        plans[key] = tg
    return plans, dup_keys, dup_codes


def compare_plans(a: pd.DataFrame, b: pd.DataFrame, atol: float) -> dict[str, Any]:
    """plans.csv 先逐格严格比较；(signal_date, plan_id) 级的目标汇总只用于定位。"""
    res = compare_rows(a, b, atol)
    pa, dka, dca = _load_plans(a)
    pb, dkb, dcb = _load_plans(b)
    bad = sorted(k for k in set(pa) | set(pb) if pa.get(k) != pb.get(k))
    res.update(
        plans_a=len(pa),
        plans_b=len(pb),
        different_plans=len(bad),
        first_different_dates=[
            {"signal_date": k[0], "plan_id": k[1], "in_a": k in pa, "in_b": k in pb}
            for k in bad[:MAX_EXAMPLES]
        ],
        duplicate_keys_a=dka[:MAX_EXAMPLES],
        duplicate_keys_b=dkb[:MAX_EXAMPLES],
        duplicate_codes_a=dca[:MAX_EXAMPLES],
        duplicate_codes_b=dcb[:MAX_EXAMPLES],
    )
    dup = bool(dka or dkb or dca or dcb)
    res["identical"] = bool(res["identical"]) and not bad and not dup
    return res


def compare_metrics(a_dir: Path, b_dir: Path, atol: float) -> dict[str, Any]:
    ma = _load_json(a_dir / "metrics.json")
    mb = _load_json(b_dir / "metrics.json")
    items: dict[str, Any] = {}
    ok = True
    for k in sorted(set(ma) | set(mb)):
        if k not in ma or k not in mb:
            items[k] = {
                "a": ma.get(k),
                "b": mb.get(k),
                "diff": None,
                "missing_in": "A" if k not in ma else "B",
            }
            ok = False
            continue
        va, vb = ma[k], mb[k]
        numeric = all(isinstance(v, int | float) and not isinstance(v, bool) for v in (va, vb))
        if numeric:
            if math.isnan(va) and math.isnan(vb):
                same, d = True, 0.0
            else:
                d = vb - va
                same = abs(d) <= atol if not math.isnan(d) else False
            items[k] = {"a": va, "b": vb, "diff": d}
        else:
            same = va == vb
            items[k] = {"a": va, "b": vb, "diff": None}
        ok = ok and same
    return {"items": items, "identical": ok}


def _flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(d, dict):
        out: dict[str, Any] = {}
        for k, v in d.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    return {prefix: d}


def compare_metadata(a_dir: Path, b_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """返回 (metadata 节：参与结论, info 节：只提示)。"""
    ma = _load_json(a_dir / "metadata.json")
    mb = _load_json(b_dir / "metadata.json")
    strict: dict[str, Any] = {}
    for k in STRICT_METADATA_KEYS:
        same = (k in ma) == (k in mb) and ma.get(k) == mb.get(k)
        strict[k] = {"same": same, "a": ma.get(k), "b": mb.get(k)}
    snap_a = (ma.get("input_manifest") or {}).get("snapshot_id")
    snap_b = (mb.get("input_manifest") or {}).get("snapshot_id")
    input_changed = snap_a != snap_b
    meta = {
        "strict": strict,
        "snapshot_id_a": snap_a,
        "snapshot_id_b": snap_b,
        "input_changed": input_changed,
        "identical": all(v["same"] for v in strict.values()) and not input_changed,
    }
    ids = {
        k: {"same": ma.get(k) == mb.get(k), "a": ma.get(k), "b": mb.get(k)}
        for k in INFO_METADATA_KEYS
    }
    ca = _flatten(_load_json(a_dir / "config.json")) if (a_dir / "config.json").is_file() else None
    cb = _flatten(_load_json(b_dir / "config.json")) if (b_dir / "config.json").is_file() else None
    config_diffs: list[dict[str, Any]] = []
    if ca is not None and cb is not None:
        for k in sorted(set(ca) | set(cb)):
            if k not in ca or k not in cb or ca[k] != cb[k]:
                config_diffs.append({"key": k, "a": ca.get(k, "<缺>"), "b": cb.get(k, "<缺>")})
    info = {
        "ids": ids,
        "config_json_compared": ca is not None and cb is not None,
        "config_diffs": config_diffs,
    }
    return meta, info


def compare_runs(a_dir: Path, b_dir: Path, atol: float = 0.0) -> dict[str, Any]:
    result: dict[str, Any] = {
        "a": str(a_dir),
        "b": str(b_dir),
        "atol": atol,
        "warnings": [],
        "sections": {},
    }
    if a_dir.resolve() == b_dir.resolve():
        result["warnings"].append("A 与 B 解析为同一目录，比较没有意义")
    sec = result["sections"]
    sec["equity"] = compare_equity(
        read_table(a_dir, "equity.csv"), read_table(b_dir, "equity.csv"), atol
    )
    for name, fname in ROW_TABLES:
        sec[name] = compare_rows(read_table(a_dir, fname), read_table(b_dir, fname), atol)
    sec["plans"] = compare_plans(
        read_table(a_dir, "plans.csv"), read_table(b_dir, "plans.csv"), atol
    )
    sec["metrics"] = compare_metrics(a_dir, b_dir, atol)
    sec["metadata"], result["info"] = compare_metadata(a_dir, b_dir)
    different = [k for k, v in sec.items() if not v["identical"]]
    result["different"] = different
    result["verdict"] = "DIFFERENT" if different else "IDENTICAL"
    return result


def _print_cols(r: dict[str, Any]) -> None:
    if r.get("columns_only_a") or r.get("columns_only_b"):
        print(f"  列集合不同：仅A有 {r['columns_only_a']}；仅B有 {r['columns_only_b']}")


def print_report(result: dict[str, Any]) -> None:
    sec = result["sections"]
    print(f"A: {result['a']}\nB: {result['b']}\natol={result['atol']}")
    for w in result["warnings"]:
        print(f"警告: {w}")
    e = sec["equity"]
    print(
        f"\n[equity] 行数 A={e['rows_a']} B={e['rows_b']} 相同={e['rows_equal']}；"
        f"日期集合相同={e['dates_equal']}"
    )
    if e.get("note"):
        print(f"  {e['note']}")
    if e["dates_only_a"] or e["dates_only_b"]:
        print(f"  仅A有: {e['dates_only_a']}  仅B有: {e['dates_only_b']}")
    if e["duplicate_dates_a"] or e["duplicate_dates_b"]:
        print(f"  重复日期 A: {e['duplicate_dates_a']}  B: {e['duplicate_dates_b']}")
    _print_cols(e)
    for col, info in e["columns"].items():
        line = f"  {col}: 最大绝对差={info['max_abs_diff']!r}（{info['max_abs_date']}）"
        if "max_rel_diff" in info:
            line += f"，最大相对差={info['max_rel_diff']!r}（{info['max_rel_date']}）"
        print(line)
    for name in [n for n, _ in ROW_TABLES] + ["plans"]:
        r = sec[name]
        print(
            f"\n[{name}] 笔数 A={r['rows_a']} B={r['rows_b']} 差={r['count_diff']}；"
            f"逐格完全相同={r['identical']}"
        )
        _print_cols(r)
        if r.get("order_only"):
            print("  仅顺序不同（行内容的多重集合相同，结论仍为 DIFFERENT）")
        for ex in r.get("examples", []):
            print(f"  差异: {json.dumps(ex, ensure_ascii=False)}")
        if name == "plans":
            print(
                f"  计划数 A={r['plans_a']} B={r['plans_b']}；目标汇总不同的计划数={r['different_plans']}"
            )
            for ex in r["first_different_dates"]:
                print(
                    f"  目标不同: {ex['signal_date']} {ex['plan_id']} "
                    f"(A有={ex['in_a']} B有={ex['in_b']})"
                )
            for k in (
                "duplicate_keys_a",
                "duplicate_keys_b",
                "duplicate_codes_a",
                "duplicate_codes_b",
            ):
                if r[k]:
                    print(f"  {k}: {r[k]}")
    print("\n[metrics]")
    for k, v in sec["metrics"]["items"].items():
        extra = f" 仅{'B' if v['missing_in'] == 'A' else 'A'}有该键" if "missing_in" in v else ""
        print(f"  {k}: A={v['a']} B={v['b']} diff={v['diff']}{extra}")
    m = sec["metadata"]
    print("\n[metadata]（严格比较）")
    for k, v in m["strict"].items():
        print(f"  {k}: {'相同' if v['same'] else '不同'}")
    if m["input_changed"]:
        print(
            "  !!! 输入数据不同，本次对照没有意义 !!! "
            f"snapshot_id A={m['snapshot_id_a']} B={m['snapshot_id_b']}"
        )
    print("\n[提示，不影响结论]")
    for k, v in result["info"]["ids"].items():
        print(
            f"  {k}: {'相同' if v['same'] else '不同'}"
            + ("" if v["same"] else f" A={v['a']} B={v['b']}")
        )
    if not result["info"]["config_json_compared"]:
        print("  config.json: 某一侧缺失，未比较")
    for d in result["info"]["config_diffs"]:
        print(f"  config.json {d['key']}: A={d['a']} B={d['b']}")
    if result["different"]:
        print(f"\nDIFFERENT: {', '.join(result['different'])}")
    else:
        print("\nIDENTICAL")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.golden_compare", description=__doc__)
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--atol", type=float, default=0.0, help="浮点绝对容差，默认 0（完全相等）")
    ap.add_argument("--json", type=Path, default=None, help="把结果同样写成 JSON")
    args = ap.parse_args(argv)
    try:
        if not math.isfinite(args.atol) or args.atol < 0:
            raise InputError(f"--atol 必须是有限且 >= 0 的数: {args.atol}")
        a_dir, b_dir = resolve_run_dir(args.a), resolve_run_dir(args.b)
        result = compare_runs(a_dir, b_dir, args.atol)
        print_report(result)
        if args.json is not None:
            args.json.write_text(
                json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
            )
    except InputError as exc:
        print(f"输入错误: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # 未预料的异常：退出码 2，不与“不同”的 1 混淆
        print(f"意外错误（{type(exc).__name__}）: {exc}", file=sys.stderr)
        return 2
    return 0 if result["verdict"] == "IDENTICAL" else 1


if __name__ == "__main__":
    sys.exit(main())
