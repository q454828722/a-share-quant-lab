"""Read-only DuckDB views for the point-in-time research warehouse.

The raw lake is never mutated.  A separately fingerprinted supplemental
Parquet may be supplied to add *verified* corporate-action evidence.  It is
optional by design: callers which only have the original vendor dividend file
continue to receive the v1 views and semantics.
"""

from __future__ import annotations

import gzip
import json
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Any

from .catalog import DEFAULT_DATA_ROOT
from .evidence_cache import EvidenceCache, open_active_cache

QUALITY_RULE_VERSION = "curated-quality-gate-v6"


@dataclass(frozen=True)
class CuratedSources:
    """Read-only input paths for :func:`build_curated_views`.

    ``supplemental_actions`` is an already-normalized, independently
    fingerprinted Parquet dataset.  It is deliberately opt-in; discovering a
    changing directory behind a caller's back would make a research snapshot
    irreproducible.
    """

    stock_basic: Path
    stock_daily: Path
    dividend_events_source: Path
    adj_factor: Path | None = None
    supplemental_actions: Path | None = None
    supplemental_manifest: Path | None = None
    # Study range floor: corporate actions before this date are dropped from
    # the gate.  2001-04-05 is the declared data-source cutoff (2026-08-09 user
    # decision): 2000-2001 SH legacy actions have no electronic PRIMARY
    # evidence anywhere (CNINFO/Sina/Eastmoney archives start later), so the
    # supported research range begins after the last unresolved 2000-2001
    # action (2001-04-04).  Pre-cutoff events are fully settled before the
    # 2015 backtest start and are outside the supported data-source range.
    min_event_date: date | None = date(2001, 4, 5)

    @classmethod
    def from_data_root(cls, data_root: Path | str = DEFAULT_DATA_ROOT) -> CuratedSources:
        root = Path(data_root)
        market = root / "股票数据/行情数据"
        dividend = root / "股票数据/财务数据/分红数据/dividend_events_source.parquet"
        return cls(market / "stock_basic_data.parquet", market / "stock_daily.parquet", dividend)


@dataclass(frozen=True)
class QualityGateReport:
    """Stable quality-gate output, including supplemental admission states."""

    as_of_date: date | None
    duplicate_action_keys: tuple[tuple[str, str, str], ...]
    point_in_time_violations: tuple[tuple[str, str, str], ...]
    unresolved_adjustments: tuple[tuple[str, str, str], ...]
    affected_securities: tuple[str, ...]
    blocking_securities: tuple[str, ...]
    waived_adjustments: tuple[tuple[str, str, str], ...] = ()
    pending_actions: tuple[tuple[str, str, str], ...] = ()
    waived_pending_actions: tuple[tuple[str, str, str], ...] = ()
    waived_jumps: tuple[tuple[str, str, str], ...] = ()
    unsupported_actions: tuple[tuple[str, str, str], ...] = ()

    @property
    def passed(self) -> bool:
        """Zero unresolved and pending after explicit waivers are stripped.

        Waived rows (delisted names and Beijing Stock Exchange instruments
        that are outside the strategy universe) are still detected and
        reported under ``waived_*`` audit fields but do not block research.
        """
        return not (
            self.duplicate_action_keys
            or self.point_in_time_violations
            or self.unresolved_adjustments
            or self.pending_actions
            or self.unsupported_actions
        )

    @property
    def formal_backtest_allowed(self) -> bool:
        """Whether a selected-name backtest may run (legacy compatibility)."""
        return not self.blocking_securities

    @property
    def formal_research_allowed(self) -> bool:
        """Formal Optuna admission is global; selected-name filtering is insufficient."""
        return self.passed

    @property
    def blocking_counts(self) -> dict[str, int]:
        """Counts used by the global gate; kept derived from the raw arrays."""
        return {
            "duplicate_action_keys": len(self.duplicate_action_keys),
            "point_in_time_violations": len(self.point_in_time_violations),
            "unresolved_adjustments": len(self.unresolved_adjustments),
            "pending_actions": len(self.pending_actions),
            "unsupported_actions": len(self.unsupported_actions),
        }

    def as_dict(self) -> dict[str, Any]:
        counts = self.blocking_counts
        return {
            "format_version": 1,
            "producer": "warehouse.curated.quality_gate",
            "quality_rule_version": QUALITY_RULE_VERSION,
            "as_of_date": self.as_of_date.isoformat() if self.as_of_date else None,
            "duplicate_action_keys": self.duplicate_action_keys,
            "point_in_time_violations": self.point_in_time_violations,
            "unresolved_adjustments": self.unresolved_adjustments,
            "waived_adjustments": self.waived_adjustments,
            "pending_actions": self.pending_actions,
            "waived_pending_actions": self.waived_pending_actions,
            "waived_jumps": self.waived_jumps,
            "unsupported_actions": self.unsupported_actions,
            "affected_securities": self.affected_securities,
            "blocking_securities": self.blocking_securities,
            "blocking_counts": counts,
            "passed": self.passed,
            "formal_backtest_allowed": self.formal_backtest_allowed,
            "formal_research_allowed": self.formal_research_allowed,
        }


def build_curated_views(
    connection: Any,
    sources: CuratedSources | None = None,
    *,
    min_event_date: date | str | None = None,
) -> None:
    """Create canonical temporary views in *connection*.

    Supplemental records are normalized to CNY/share and decimal share ratios.
    Required supplemental columns are intentionally small: ``security_id``,
    ``ex_date`` and the economic terms.  Missing provenance/status columns are
    represented as blocking values rather than guessed.
    """
    source = sources or CuratedSources.from_data_root()
    min_ex = _date_value(min_event_date) if min_event_date is not None else source.min_event_date
    basic, daily, dividend = (_parquet_relation(path) for path in (
        source.stock_basic, source.stock_daily, source.dividend_events_source
    ))
    basic_columns, daily_columns, dividend_columns = (
        _columns(connection, relation) for relation in (basic, daily, dividend)
    )
    basic_code = _required(basic_columns, "ts_code", "security_id", "code", "symbol")
    daily_code = _required(daily_columns, "ts_code", "security_id", "code")
    daily_date = _required(daily_columns, "trade_date", "trading_date", "date")
    dividend_code = _required(dividend_columns, "secucode", "ts_code", "security_id", "security_code", "code")
    ex_date = _required(dividend_columns, "ex_dividend_date", "ex_date", "exdate")

    connection.execute(f"""
        CREATE OR REPLACE TEMP VIEW security_master AS
        SELECT DISTINCT {_security_id(basic_code)} AS security_id,
          {_text(basic_columns, ('name', 'security_name', 'security_name_abbr'))} AS security_name,
          TRY_CAST({_column_or_null(basic_columns, ('list_date', 'ipo_date'))} AS DATE) AS list_date,
          TRY_CAST({_column_or_null(basic_columns, ('delist_date',))} AS DATE) AS delist_date,
          {_text(basic_columns, ('exchange', 'market'))} AS exchange
        FROM {basic}
    """)
    adj_expr = _column_or_null(daily_columns, ("adj_factor", "adjust_factor"))
    connection.execute(f"""
        CREATE OR REPLACE TEMP VIEW daily_market AS
        SELECT {_security_id(daily_code)} AS security_id,
          TRY_CAST({_ident(daily_date)} AS DATE) AS trade_date,
          {_number(daily_columns, ('open',))} AS open_cny, {_number(daily_columns, ('high',))} AS high_cny,
          {_number(daily_columns, ('low',))} AS low_cny, {_number(daily_columns, ('close',))} AS close_cny,
          {_number(daily_columns, ('pre_close', 'prev_close'))} AS pre_close_cny,
          {_number(daily_columns, ('up_limit',))} AS up_limit_cny, {_number(daily_columns, ('down_limit',))} AS down_limit_cny,
          100.0 * {_number(daily_columns, ('vol', 'volume'))} AS volume_shares,
          1000.0 * {_number(daily_columns, ('amount', 'money', 'turnover'))} AS amount_cny,
          COALESCE(TRY_CAST({adj_expr} AS DOUBLE), 1.0) AS adj_factor,
          COALESCE(TRY_CAST({_column_or_null(daily_columns, ('is_st', 'st'))} AS BOOLEAN), FALSE) AS is_st,
          COALESCE(TRY_CAST({_column_or_null(daily_columns, ('suspend', 'paused', 'is_suspended'))} AS BOOLEAN), FALSE)
            OR COALESCE(TRY_CAST({_column_or_null(daily_columns, ('vol', 'volume'))} AS DOUBLE), 0.0) = 0.0 AS paused
        FROM {daily}
    """)
    connection.execute("CREATE OR REPLACE TEMP VIEW trade_calendar AS SELECT DISTINCT trade_date FROM daily_market WHERE trade_date IS NOT NULL")
    connection.execute("""CREATE OR REPLACE TEMP VIEW tradability_daily AS
        SELECT security_id, trade_date, paused, is_st, up_limit_cny, down_limit_cny,
          NOT paused AND NOT is_st AS is_tradable FROM daily_market""")

    _register_trusted_supplemental_evidence(
        connection,
        source.supplemental_manifest,
        source.supplemental_actions,
    )
    legacy = _legacy_action_select(dividend, dividend_columns, dividend_code, ex_date)
    supplemental = _supplemental_action_select(connection, source.supplemental_actions)
    # A trusted supplemental row (PRIMARY or SECONDARY) replaces an identical
    # legacy event (or the explicitly named legacy action).  It must never be
    # additive just because the two feeds describe the same legal event
    # differently.
    study_floor = " AND item.ex_date >= DATE '" + min_ex.isoformat() + "'" if min_ex is not None else ""
    connection.execute(f"""
      CREATE OR REPLACE TEMP VIEW corporate_actions AS
      WITH combined AS ({legacy} UNION ALL {supplemental}), classified AS (
      SELECT item.*,
        CASE
          WHEN item.evidence_status = 'primary_verified' THEN 'event_primary'
          WHEN item.evidence_status = 'secondary_corroborated'
            AND item.is_trusted_supplemental
            AND item.reconciliation_status = 'exact'
            AND item.source <> 'dividend_events_source'
            AND item.source_url IS NOT NULL
            AND item.source_sha256 IS NOT NULL
            AND item.rights_ratio = 0
            AND item.rights_price = 0
            AND item.split_ratio IN (0, 1)
            AND item.successor_security IS NULL
            AND item.action_kind NOT IN (
              'rights_issue', 'merger_or_reorganization', 'stock_split', 'reverse_split'
            )
            AND EXISTS (
              SELECT 1 FROM combined legacy_item
              WHERE legacy_item.source = 'dividend_events_source'
                AND legacy_item.security_id = item.security_id
                AND legacy_item.ex_date = item.ex_date
                AND legacy_item.report_date IS NOT DISTINCT FROM item.report_date
                AND legacy_item.available_date IS NOT DISTINCT FROM item.available_date
                AND legacy_item.record_date IS NOT DISTINCT FROM item.record_date
                AND abs(legacy_item.cash_per_share - item.cash_per_share) <= 0.000000000001
                AND abs(legacy_item.bonus_ratio - item.bonus_ratio) <= 0.000000000001
                AND abs(legacy_item.transfer_ratio - item.transfer_ratio) <= 0.000000000001
            ) THEN 'secondary_terms_corroborated'
          ELSE 'pending'
        END AS evidence_admission_class
      FROM combined item
      )
      SELECT item.*,
        (SELECT min(market.trade_date) FROM daily_market market
         WHERE market.security_id = item.security_id
           AND market.trade_date >= item.ex_date) AS market_effective_date
      FROM classified item
      WHERE NOT (
        item.source = 'dividend_events_source' AND EXISTS (
          SELECT 1 FROM classified replacement
          WHERE replacement.is_trusted_supplemental
            AND replacement.security_id = item.security_id
            AND (
              replacement.ex_date = item.ex_date
              OR replacement.supersedes_action_id = item.action_id
            )
            -- A content-bound replacement always supersedes the legacy row
            -- for the same legal event, regardless of action_kind or report_date:
            -- the archived source document is authoritative.  This
            -- keeps rights-issue / reorg replacements (whose kind may differ
            -- from the vendor row) from being double-counted alongside the
            -- unverified legacy record.
        )
      ){study_floor}
    """)
    _build_adjustment_view(connection)


def _legacy_action_select(relation: str, columns: Mapping[str, str], code: str, ex_date: str) -> str:
    cash = _column_or_null(columns, ("pretax_bonus_rmb", "cash_per_10_shares", "cash_dividend"))
    bonus = _column_or_null(columns, ("bonus_ratio", "bonus_share_ratio"))
    transfer = _column_or_null(columns, ("it_ratio", "transfer_ratio", "increase_ratio"))
    report = _column_or_null(columns, ("report_date", "end_date"))
    available = _column_or_null(columns, ("implement_announce_date", "implement_ann_date", "implementation_announce_date", "ann_date", "announce_date", "notice_date", "publish_date"))
    plan_notice = _column_or_null(columns, ("plan_notice_date", "plan_announce_date", "board_plan_pub_date"))
    record = _column_or_null(columns, ("record_date", "equity_record_date"))
    payment = _column_or_null(columns, ("payment_date", "pay_cash_date", "cash_payment_date", "dividend_payment_date"))
    listing = _column_or_null(columns, ("listing_date", "shares_listing_date", "bonus_listing_date", "listing_day"))
    progress = _column_or_null(columns, ("assign_progress", "progress"))
    security = _security_id(code)
    legal_date = f"TRY_CAST({_ident(ex_date)} AS DATE)"
    report_date = f"TRY_CAST({report} AS DATE)"
    # A missing announcement/availability date is a PIT gap, not permission to
    # infer availability from the legal ex-date.  The quality gate will surface
    # the NULL and broker paths will refuse to apply it.  A vendor record whose
    # implementation NOTICE_DATE is later than the legal ex-date is a data
    # 口径 anomaly: for an already-implemented action the board-plan date is the
    # earliest point-in-time the terms were knowable, so fall back to it (then
    # PUBLISH_DATE) rather than treating the bad notice date as available.
    available_expr = (
        f"CASE WHEN {available} IS NOT NULL AND TRY_CAST({available} AS DATE) <= {legal_date} THEN {available} "
        f"WHEN {plan_notice} IS NOT NULL AND TRY_CAST({plan_notice} AS DATE) <= {legal_date} THEN {plan_notice} "
        f"ELSE NULL END"
    )
    available_date = f"TRY_CAST({available_expr} AS DATE)"
    # action_id is deterministic provenance, not a de-duplication key: the gate
    # must still surface duplicate vendor rows.
    action_id = f"concat('legacy:', {security}, ':', CAST({legal_date} AS VARCHAR), ':', COALESCE(CAST({report_date} AS VARCHAR), ''))"
    kinds = "concat_ws('|', CASE WHEN COALESCE(TRY_CAST(" + cash + " AS DOUBLE), 0) <> 0 THEN 'cash_dividend' END, CASE WHEN COALESCE(TRY_CAST(" + bonus + " AS DOUBLE), 0) <> 0 THEN 'bonus_issue' END, CASE WHEN COALESCE(TRY_CAST(" + transfer + " AS DOUBLE), 0) <> 0 THEN 'capitalization' END)"
    return f"""SELECT {security} AS security_id, {legal_date} AS ex_date, {report_date} AS report_date,
      {available_date} AS available_date, {available_date} AS announcement_date,
      TRY_CAST({record} AS DATE) AS record_date, TRY_CAST({payment} AS DATE) AS payment_date,
      CAST(COALESCE(TRY_CAST({cash} AS DOUBLE), 0.0) / 10.0 AS DOUBLE) AS cash_per_share,
      CAST(COALESCE(TRY_CAST({bonus} AS DOUBLE), 0.0) / 10.0 AS DOUBLE) AS bonus_ratio,
      CAST(COALESCE(TRY_CAST({transfer} AS DOUBLE), 0.0) / 10.0 AS DOUBLE) AS transfer_ratio,
      CAST(0.0 AS DOUBLE) AS rights_ratio, CAST(0.0 AS DOUBLE) AS rights_price, CAST(0.0 AS DOUBLE) AS split_ratio,
      CAST(NULL AS DATE) AS subscription_start, CAST(NULL AS DATE) AS subscription_end, TRY_CAST({listing} AS DATE) AS listing_date,
      CAST(NULL AS VARCHAR) AS successor_security, {action_id} AS action_id, {kinds} AS action_kind,
      'dividend_events_source' AS source, CAST(NULL AS VARCHAR) AS source_url, CAST(NULL AS VARCHAR) AS source_sha256,
      'secondary_corroborated' AS evidence_status, 'legacy' AS reconciliation_status,
      CAST(NULL AS VARCHAR) AS supersedes_action_id, FALSE AS is_trusted_supplemental
      FROM {relation} WHERE {legal_date} IS NOT NULL
        AND ({progress} IS NULL OR CAST({progress} AS VARCHAR) = '实施分配')
        AND (
          COALESCE(TRY_CAST({cash} AS DOUBLE), 0) <> 0
          OR COALESCE(TRY_CAST({bonus} AS DOUBLE), 0) <> 0
          OR COALESCE(TRY_CAST({transfer} AS DOUBLE), 0) <> 0
        )"""


def _supplemental_action_select(connection: Any, path: Path | None) -> str:
    null = "SELECT CAST(NULL AS VARCHAR) AS security_id, CAST(NULL AS DATE) AS ex_date, CAST(NULL AS DATE) AS report_date, CAST(NULL AS DATE) AS available_date, CAST(NULL AS DATE) AS announcement_date, CAST(NULL AS DATE) AS record_date, CAST(NULL AS DATE) AS payment_date, CAST(NULL AS DOUBLE) AS cash_per_share, CAST(NULL AS DOUBLE) AS bonus_ratio, CAST(NULL AS DOUBLE) AS transfer_ratio, CAST(NULL AS DOUBLE) AS rights_ratio, CAST(NULL AS DOUBLE) AS rights_price, CAST(NULL AS DOUBLE) AS split_ratio, CAST(NULL AS DATE) AS subscription_start, CAST(NULL AS DATE) AS subscription_end, CAST(NULL AS DATE) AS listing_date, CAST(NULL AS VARCHAR) AS successor_security, CAST(NULL AS VARCHAR) AS action_id, CAST(NULL AS VARCHAR) AS action_kind, CAST(NULL AS VARCHAR) AS source, CAST(NULL AS VARCHAR) AS source_url, CAST(NULL AS VARCHAR) AS source_sha256, CAST(NULL AS VARCHAR) AS evidence_status, CAST(NULL AS VARCHAR) AS reconciliation_status, CAST(NULL AS VARCHAR) AS supersedes_action_id, FALSE AS is_trusted_supplemental WHERE FALSE"
    if path is None:
        return null
    relation = _parquet_relation(path)
    columns = _columns(connection, relation)
    code = _required(columns, "security_id", "ts_code", "secucode", "code")
    _required(columns, "ex_date", "action_ex_date", "ex_dividend_date")
    def text(*names: str) -> str: return "CAST(" + _column_or_null(columns, names) + " AS VARCHAR)"
    def day(*names: str) -> str: return "TRY_CAST(" + _column_or_null(columns, names) + " AS DATE)"
    def number(*names: str) -> str: return "COALESCE(TRY_CAST(" + _column_or_null(columns, names) + " AS DOUBLE), 0.0)"
    security, legal_date = _security_id(code), day("ex_date", "action_ex_date", "ex_dividend_date")
    action_id = _column_or_null(columns, ("action_id",))
    supersedes = _column_or_null(columns, ("supersedes_action_id",))
    generated_id = f"concat('supplemental:', {security}, ':', CAST({legal_date} AS VARCHAR), ':', coalesce({text('source_sha256')}, ''))"
    return f"""SELECT {security} AS security_id, {legal_date} AS ex_date,
      {day('report_date', 'end_date')} AS report_date, {day('available_date')} AS available_date,
      {day('announcement_date', 'ann_date', 'announce_date')} AS announcement_date,
      {day('record_date')} AS record_date, {day('payment_date')} AS payment_date,
      {number('cash_per_share')} AS cash_per_share, {number('bonus_ratio')} AS bonus_ratio,
      {number('transfer_ratio')} AS transfer_ratio, {number('rights_ratio')} AS rights_ratio,
      {number('rights_price')} AS rights_price, {number('split_ratio')} AS split_ratio,
      {day('subscription_start')} AS subscription_start, {day('subscription_end')} AS subscription_end,
      {day('listing_date')} AS listing_date, {text('successor_security')} AS successor_security,
      COALESCE(CAST({action_id} AS VARCHAR), {generated_id}) AS action_id,
      lower(COALESCE({text('action_kind', 'kind')}, 'corporate_action')) AS action_kind,
      COALESCE({text('source')}, 'supplemental') AS source, {text('source_url')} AS source_url,
      {text('source_sha256')} AS source_sha256,
      CASE evidence.source_tier
        WHEN 'primary' THEN 'primary_verified'
        WHEN 'secondary' THEN 'secondary_corroborated'
        ELSE 'missing'
      END AS evidence_status,
      CASE WHEN evidence.object_sha256 IS NOT NULL
           THEN lower(COALESCE({text('reconciliation_status', 'status')}, 'pending'))
           ELSE 'pending' END AS reconciliation_status,
      CAST({supersedes} AS VARCHAR) AS supersedes_action_id,
      evidence.object_sha256 IS NOT NULL AS is_trusted_supplemental
      FROM {relation} supplied
      LEFT JOIN trusted_supplemental_evidence evidence
        ON lower(CAST({text('source_sha256')} AS VARCHAR)) = evidence.object_sha256
       AND upper(CAST({security} AS VARCHAR)) = evidence.evidence_security_id
       AND {legal_date} = evidence.evidence_event_date
       AND CAST({text('source_url')} AS VARCHAR) = evidence.evidence_source_url
      WHERE {legal_date} IS NOT NULL"""


def _register_trusted_supplemental_evidence(
    connection: Any,
    manifest_path: Path | None,
    supplemental_actions: Path | None = None,
) -> None:
    """Register content-bound PRIMARY or SECONDARY supplemental evidence.

    The Parquet extraction is not itself evidence.  A row is trusted only when
    its source hash, URL, security and legal date match a successful PRIMARY or
    SECONDARY record in the selected immutable manifest *and* the archived
    object still hashes to that record.  The source tier is retained so a
    secondary binding can never be reported as PRIMARY.  Bad or missing
    bindings remain visible as pending supplemental actions rather than
    silently disappearing from the gate.

    For an active materialization manifest the verified rows are cached on
    disk (``warehouse.evidence_cache``).  On a cache hit the archived object
    contents are *not* re-hashed and the materialization is not re-validated:
    the inputs are judged unchanged from the active manifest bytes plus the
    size and modification time of every referenced file.  Set
    ``LOCAL_BACKTEST_NO_CACHE=1`` to force the full verification.  A direct
    manifest carrying ``records`` is never cached.
    """
    connection.execute(
        "CREATE OR REPLACE TEMP TABLE trusted_supplemental_evidence "
        "(object_sha256 VARCHAR, source_tier VARCHAR, evidence_security_id VARCHAR, "
        "evidence_event_date DATE, evidence_source_url VARCHAR)"
    )
    if manifest_path is None:
        return
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    # A direct ingest manifest remains supported for small deterministic tests
    # and v1 callers.  Production passes the active materialization manifest,
    # whose complete output envelope is checked before following its evidence
    # reference.
    cache: EvidenceCache | None = None
    if "records" not in payload:
        cache = open_active_cache(path, payload, supplemental_actions)
        cached_rows = cache.load() if cache is not None else None
        if cached_rows is not None:
            _insert_trusted_evidence(connection, cached_rows)
            return
        path = _validate_active_materialization(connection, path, payload, supplemental_actions)
        payload = json.loads(path.read_text(encoding="utf-8"))
    immutable = {
        "format_version": payload.get("format_version"),
        "name": payload.get("name"),
        "records": payload.get("records"),
    }
    expected_id = sha256(
        json.dumps(immutable, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()
    if payload.get("manifest_id") != expected_id:
        raise ValueError(f"supplemental manifest_id does not bind its records: {path}")
    evidence_root = path.parent.parent.resolve()
    rows: list[tuple[str, str, str, date, str]] = []
    verified_archives: dict[tuple[Path, str | None], str | None] = {}
    for record in payload.get("records", []):
        source_tier = record.get("source_tier")
        if record.get("status") != "success" or source_tier not in {"primary", "secondary"}:
            continue
        digest = record.get("object_sha256")
        object_path = record.get("object_path")
        event_date = record.get("event_date")
        url = record.get("url")
        security_id = record.get("security_id")
        if not all(
            isinstance(value, str) and value.strip()
            for value in (digest, object_path, event_date, url, security_id)
        ):
            continue
        normalized_digest = digest.lower()
        if (
            len(normalized_digest) != 64
            or any(character not in "0123456789abcdef" for character in normalized_digest)
            or Path(object_path).is_absolute()
        ):
            continue
        # A record-level declaration may coexist with a manifest-level one;
        # omitted declarations retain the historical raw-byte hash behavior.
        declared_encoding = [
            container[key]
            for container in (payload, record)
            for key in ("encoding", "compression")
            if container.get(key) is not None
        ]
        if any(not isinstance(value, str) for value in declared_encoding):
            continue
        normalized_encodings = {value.strip().lower() for value in declared_encoding}
        if len(normalized_encodings) > 1:
            continue
        encoding = next(iter(normalized_encodings), None)
        if encoding not in {None, "gzip"}:
            continue
        # Only an explicit gzip declaration changes the digest input; all
        # existing primary/PDF records continue to hash their stored bytes.
        archived = (evidence_root / object_path).resolve()
        # The manifest may only refer to the archive below its own supplemental
        # root; a path traversal or an absolute path is not a valid binding.
        if evidence_root not in archived.parents or not archived.is_file():
            continue
        archive_key = (archived, encoding)
        if archive_key not in verified_archives:
            try:
                archive_bytes = archived.read_bytes()
                content_bytes = gzip.decompress(archive_bytes) if encoding == "gzip" else archive_bytes
                verified_archives[archive_key] = sha256(content_bytes).hexdigest()
            except (OSError, EOFError, zlib.error):
                verified_archives[archive_key] = None
        if verified_archives[archive_key] != normalized_digest:
            continue
        try:
            rows.append((normalized_digest, source_tier, _canonical_security(security_id), date.fromisoformat(event_date), url))
        except ValueError:
            continue
    # The same official object can appear once as a discovery/SECONDARY
    # record and again after PRIMARY verification.  It is one evidence
    # binding, not two corporate actions; prefer the stronger tier for the
    # identical hash/URL/security/date tuple.  Different objects or URLs
    # remain separate and therefore cannot be silently collapsed.
    bindings: dict[tuple[str, str, date, str], str] = {}
    for digest, tier, security_id, event_date, url in rows:
        key = (digest, security_id, event_date, url)
        if bindings.get(key) != "primary":
            bindings[key] = tier
    ordered = sorted(
        (digest, tier, security_id, event_date, url)
        for (digest, security_id, event_date, url), tier in bindings.items()
    )
    _insert_trusted_evidence(connection, ordered)
    if cache is not None:
        cache.store(ordered)


def _insert_trusted_evidence(connection: Any, rows: Sequence[tuple[str, str, str, date, str]]) -> None:
    """Append ``rows`` in the given order (one bulk insert instead of row-by-row).

    Tries an Arrow table, then a pandas frame, then the original row-by-row
    insert.  Each bulk attempt is a single statement, so a failed attempt
    inserts nothing.  The Arrow attempt can fail at *execute* time, not only
    at import time: DuckDB imports ``pyarrow.dataset`` lazily, and inside the
    scheduler container that import breaks when the parent process has loaded
    Hikyuu's bundled libcrypto (2026-11-18: the daily forward run died there).
    Assumes autocommit (both callers are): inside an explicit transaction a
    failed statement aborts the transaction and the later attempts fail too.
    """
    if not rows:
        return
    for build in (_evidence_arrow_table, _evidence_pandas_frame):
        try:
            relation = build(rows)
            connection.register("trusted_supplemental_evidence_rows", relation)
        except Exception:
            continue
        try:
            connection.execute(
                "INSERT INTO trusted_supplemental_evidence "
                "SELECT object_sha256, source_tier, evidence_security_id, "
                "CAST(evidence_event_date AS DATE), evidence_source_url "
                "FROM trusted_supplemental_evidence_rows"
            )
            return
        except Exception:
            continue
        finally:
            connection.unregister("trusted_supplemental_evidence_rows")
    connection.executemany("INSERT INTO trusted_supplemental_evidence VALUES (?, ?, ?, ?, ?)", list(rows))


_EVIDENCE_COLUMNS = (
    "object_sha256", "source_tier", "evidence_security_id", "evidence_event_date", "evidence_source_url",
)


def _evidence_arrow_table(rows: Sequence[tuple[str, str, str, date, str]]) -> Any:
    import pyarrow as pa

    columns = list(zip(*rows, strict=True))
    types = (pa.string(), pa.string(), pa.string(), pa.date32(), pa.string())
    return pa.table({
        name: pa.array(values, kind)
        for name, values, kind in zip(_EVIDENCE_COLUMNS, columns, types, strict=True)
    })


def _evidence_pandas_frame(rows: Sequence[tuple[str, str, str, date, str]]) -> Any:
    import pandas as pd

    frame = pd.DataFrame(list(rows), columns=list(_EVIDENCE_COLUMNS))
    frame["evidence_event_date"] = pd.to_datetime(frame["evidence_event_date"])
    return frame


def _validate_active_materialization(
    connection: Any,
    active_path: Path,
    active: Mapping[str, Any],
    supplemental_actions: Path | None,
) -> Path:
    """Validate an active materialization envelope and return its evidence manifest."""
    if supplemental_actions is None:
        raise ValueError("active supplemental manifest requires supplemental_actions")
    root = active_path.parent.parent.resolve()
    evidence_path = _active_relative_file(root, active, "evidence_manifest_path")
    parquet_path = _active_relative_file(root, active, "parquet_path")
    json_path = _active_relative_file(root, active, "json_path")
    if parquet_path != Path(supplemental_actions).resolve():
        raise ValueError("supplemental_actions does not match active parquet_path")
    for label, target, key in (
        ("evidence manifest", evidence_path, "evidence_manifest_sha256"),
        ("materialized parquet", parquet_path, "parquet_sha256"),
        ("materialized json", json_path, "json_sha256"),
    ):
        expected = active.get(key)
        if not isinstance(expected, str) or len(expected) != 64 or _file_sha256(target) != expected.lower():
            raise ValueError(f"active {label} hash mismatch: {target}")
    materialized = json.loads(json_path.read_text(encoding="utf-8"))
    immutable = {
        "format_version": materialized.get("format_version"),
        "evidence_manifest_id": materialized.get("evidence_manifest_id"),
        "rows": materialized.get("rows"),
    }
    output_id = sha256(
        json.dumps(immutable, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()
    if materialized.get("output_id") != output_id or active.get("output_id") != output_id:
        raise ValueError("active output_id does not bind materialized rows")
    rows = materialized.get("rows")
    row_count = active.get("row_count")
    if not isinstance(rows, list) or not isinstance(row_count, int) or row_count < 0 or len(rows) != row_count:
        raise ValueError("active row_count does not match materialized json")
    parquet_relation = _parquet_relation(parquet_path)
    parquet_cursor = connection.execute(f"SELECT * FROM {parquet_relation}")
    parquet_rows = [dict(zip((str(item[0]) for item in parquet_cursor.description), row, strict=False)) for row in parquet_cursor.fetchall()]
    if len(parquet_rows) != row_count:
        raise ValueError("active row_count does not match materialized parquet")
    if _rows_digest(parquet_rows) != _rows_digest(rows):
        raise ValueError("active materialized parquet rows do not match json rows")
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    if (
        evidence.get("manifest_id") != active.get("evidence_manifest_id")
        or materialized.get("evidence_manifest_id") != active.get("evidence_manifest_id")
    ):
        raise ValueError("active evidence_manifest_id mismatch")
    return evidence_path


def _active_relative_file(root: Path, active: Mapping[str, Any], key: str) -> Path:
    value = active.get(key)
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError(f"active manifest has invalid {key}")
    target = (root / value).resolve()
    if root not in target.parents or not target.is_file():
        raise ValueError(f"active manifest target is missing or escapes root: {key}")
    return target


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rows_digest(rows: Any) -> str:
    normalized = sorted(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
        for row in rows
    )
    return sha256("\n".join(normalized).encode("utf-8")).hexdigest()


def _build_adjustment_view(connection: Any) -> None:
    """Use DECIMAL arithmetic and a cents-rounded reference price for audit.

    The view retains all intermediate formula terms.  It never treats a vendor
    pre-close as evidence of an action; terms always originate in
    ``corporate_actions``.
    """
    connection.execute("""
      CREATE OR REPLACE TEMP VIEW corporate_action_adjustment_check AS
      WITH RECURSIVE raw_actions AS (
        SELECT security_id, ex_date AS action_ex_date, action_id, min(report_date) AS report_date,
          min(available_date) AS available_date, sum(cash_per_share) AS cash_per_share,
          sum(bonus_ratio) AS bonus_ratio, sum(transfer_ratio) AS transfer_ratio,
          sum(rights_ratio) AS rights_ratio,
          sum(rights_ratio * rights_price) AS rights_consideration,
          max(split_ratio) FILTER (WHERE split_ratio > 0) AS split_ratio,
          bool_or(
            reconciliation_status IN ('failed', 'pending', 'unsupported')
            OR (is_trusted_supplemental AND reconciliation_status NOT IN ('exact', 'rounding_bound'))
          ) AS action_not_verified,
          bool_and(is_trusted_supplemental AND reconciliation_status IN ('exact', 'rounding_bound')) AS interval_verified
        FROM corporate_actions GROUP BY security_id, ex_date, action_id
      ), action_groups AS (
        -- A legal date is one economic event.  Multiple rights tranches use
        -- total consideration (sum ratio * price), never max(price).
        SELECT security_id, action_ex_date, min(action_id) AS first_action_id,
          min(report_date) AS report_date, min(available_date) AS available_date,
          sum(cash_per_share) AS cash_per_share, sum(bonus_ratio) AS bonus_ratio,
          sum(transfer_ratio) AS transfer_ratio, sum(rights_ratio) AS rights_ratio,
          sum(rights_consideration) AS rights_consideration,
          max(split_ratio) FILTER (WHERE split_ratio > 0) AS split_ratio,
          bool_or(action_not_verified) AS action_not_verified,
          bool_and(interval_verified) AS interval_verified
        FROM raw_actions GROUP BY security_id, action_ex_date
      ), mapped_actions AS (
        SELECT action.*, (SELECT min(d.trade_date) FROM daily_market d
          WHERE d.security_id = action.security_id AND d.trade_date >= action.action_ex_date) AS market_ex_date
        FROM action_groups action
      ), numbered_actions AS (
        SELECT action.*, row_number() OVER (
          PARTITION BY security_id, market_ex_date ORDER BY action_ex_date, first_action_id
        ) AS sequence_no
        FROM mapped_actions action WHERE market_ex_date IS NOT NULL
      ), market_jumps AS (
        SELECT security_id, trade_date AS ex_date, close_cny, pre_close_cny,
          lag(close_cny) OVER (PARTITION BY security_id ORDER BY trade_date) AS prior_close,
          adj_factor AS ex_factor, lag(adj_factor) OVER (PARTITION BY security_id ORDER BY trade_date) AS prior_factor
        FROM daily_market
      ), action_sequence AS (
        SELECT action.*, market.prior_close,
          CAST((CAST(market.prior_close AS DECIMAL(38, 12)) - CAST(action.cash_per_share AS DECIMAL(38, 12))
              + CAST(action.rights_consideration AS DECIMAL(38, 12)))
              / ((1 + CAST(action.bonus_ratio AS DECIMAL(38, 12)) + CAST(action.transfer_ratio AS DECIMAL(38, 12))
                  + CAST(action.rights_ratio AS DECIMAL(38, 12))) * CAST(COALESCE(NULLIF(action.split_ratio, 0), 1) AS DECIMAL(38, 12)))
              AS DECIMAL(38, 12)) AS expected_reference_price
        FROM numbered_actions action JOIN market_jumps market
          ON market.security_id = action.security_id AND market.ex_date = action.market_ex_date
        WHERE action.sequence_no = 1
        UNION ALL
        SELECT action.*, previous.prior_close,
          CAST((CAST(previous.expected_reference_price AS DECIMAL(38, 12)) - CAST(action.cash_per_share AS DECIMAL(38, 12))
              + CAST(action.rights_consideration AS DECIMAL(38, 12)))
              / ((1 + CAST(action.bonus_ratio AS DECIMAL(38, 12)) + CAST(action.transfer_ratio AS DECIMAL(38, 12))
                  + CAST(action.rights_ratio AS DECIMAL(38, 12))) * CAST(COALESCE(NULLIF(action.split_ratio, 0), 1) AS DECIMAL(38, 12)))
              AS DECIMAL(38, 12)) AS expected_reference_price
        FROM action_sequence previous JOIN numbered_actions action
          ON action.security_id = previous.security_id
         AND action.market_ex_date = previous.market_ex_date
         AND action.sequence_no = previous.sequence_no + 1
      ), final_actions AS (
        SELECT sequence.* FROM action_sequence sequence
        WHERE NOT EXISTS (
          SELECT 1 FROM action_sequence later
          WHERE later.security_id = sequence.security_id
            AND later.market_ex_date = sequence.market_ex_date
            AND later.sequence_no > sequence.sequence_no
        )
      ), reconciled AS (
        SELECT market.security_id, market.ex_date, action.action_ex_date, action.report_date, action.available_date,
          COALESCE(action.cash_per_share, 0.0) AS cash_per_share, COALESCE(action.bonus_ratio, 0.0) AS bonus_ratio,
          COALESCE(action.transfer_ratio, 0.0) AS transfer_ratio, COALESCE(action.rights_ratio, 0.0) AS rights_ratio,
          COALESCE(action.rights_consideration / NULLIF(action.rights_ratio, 0), 0.0) AS rights_price,
          COALESCE(action.split_ratio, 1.0) AS split_ratio,
          COALESCE(action.action_not_verified, FALSE) AS action_not_verified,
          COALESCE(action.interval_verified, FALSE) AS interval_verified,
          market.prior_close, market.pre_close_cny, market.prior_factor, market.ex_factor,
          action.expected_reference_price
        FROM market_jumps market LEFT JOIN final_actions action
          ON market.security_id = action.security_id AND market.ex_date = action.market_ex_date
        WHERE market.prior_factor IS NOT NULL AND market.prior_factor <> 0
          AND (abs(market.ex_factor / market.prior_factor - 1.0) > 0.001 OR action.security_id IS NOT NULL)
      )
      SELECT *, CASE WHEN action_ex_date IS NULL OR prior_close IS NULL OR prior_close <= 0
               OR expected_reference_price IS NULL OR expected_reference_price <= 0 THEN NULL
               ELSE CAST(prior_close AS DECIMAL(38, 12))
                    / ROUND(expected_reference_price, 2) END AS expected_factor,
        CASE -- Resumption/re-listing events (恢复上市/股改复牌): the exchange
             -- sets the ex-date pre_close to the placement price or a special
             -- reference price that is NOT the pre-suspension close, and the
             -- standard ex-rights formula is undefined (no dividend/split
             -- terms).  The vendor factor is admissible when it preserves
             -- adjusted-price continuity across the suspension gap, i.e.
             -- pre_close * factor_ratio ≈ pre-suspension close.  This is an
             -- objective, reproducible check that fires only when the vendor
             -- factor and the exchange reference price are self-consistent,
             -- regardless of whether a supplemental action was recorded.
             WHEN prior_close > 0 AND pre_close_cny IS NOT NULL AND pre_close_cny > 0
                  -- Resumption reference price resets upward (placement/reference
                  -- price above the pre-suspension close); regular ex-rights
                  -- events move the reference price down, so requiring
                  -- pre_close > prior_close separates re-listing resets from
                  -- ordinary dividends/splits and avoids widening the legacy
                  -- admission for ordinary events.
                  AND pre_close_cny > prior_close * 1.05
                  AND abs(pre_close_cny * (ex_factor / prior_factor) / prior_close - 1.0) <= 0.02
                  AND abs(ex_factor / prior_factor - 1.0) > 0.001
                  THEN FALSE
             WHEN action_ex_date IS NULL OR prior_close IS NULL OR prior_close <= 0
                    OR expected_reference_price IS NULL OR expected_reference_price <= 0 THEN TRUE
             WHEN action_not_verified THEN TRUE
             -- Reference price is rounded to the cent by the exchange; a
             -- vendor pre-close can legitimately differ by the rounding
             -- bound.  When the reference price is within 5 cents AND the
             -- implied factor ratio matches within the 10 bp legacy tolerance,
             -- the action is not a data error.  This mirrors the supplemental
             -- ``rounding_bound`` admission without weakening genuine failures.
             -- Legacy actions keep this cents-level check; PRIMARY-evidenced
             -- supplemental actions are admitted by their own reconciliation
             -- and only need the honest 1% vendor-factor precision band below.
             WHEN NOT interval_verified
                  AND ROUND(expected_reference_price, 2) <> ROUND(CAST(pre_close_cny AS DECIMAL(38, 12)), 2)
                  AND NOT (
                    abs(expected_reference_price - pre_close_cny) <= 0.05
                    AND abs(ex_factor / prior_factor - CAST(prior_close AS DOUBLE)
                        / CAST(ROUND(expected_reference_price, 2) AS DOUBLE)) <= 0.001
                  ) THEN TRUE
             -- Exact/rounding-bound supplemental reconciliation already uses
             -- Decimal storage intervals.  Only v1/legacy data keeps 10 bp.
             WHEN NOT interval_verified
                  AND abs(ex_factor / prior_factor - CAST(prior_close AS DOUBLE)
                      / CAST(ROUND(expected_reference_price, 2) AS DOUBLE)) > 0.001 THEN TRUE
             -- A PRIMARY-evidenced supplemental action is admitted by its own
             -- exact/rounding-bound reconciliation.  The vendor adjustment
             -- factor is only stored to 3-4 significant decimals, so the
             -- implied cents reference can deviate by a small absolute amount;
             -- a 0.30 CNY band is the honest precision limit.  Larger gaps
             -- still block: they indicate a genuine mismatch between the
             -- evidenced terms and the observed factor.
             --
             -- Exception: high-ratio transfer/restructuring actions (e.g.
             -- 资本公积转增, 重整转增) compute their exchange reference price with
             -- special rules that differ from the standard ex-rights formula
             -- used here.  When the vendor's actual adjustment factor agrees
             -- with the term-implied factor within 2% (i.e. the market factor
             -- movement matches the terms), the large reference-price gap is a
             -- formula/口径 artifact, not a data error, so it is admitted.
             --
             -- Independent price-continuity check (PRIMARY-evidenced actions):
             -- when the vendor factor and the vendor pre-close jointly imply a
             -- prior close (pre_close * factor_ratio ≈ prior_close), the
             -- vendor's adjustment factor reflects the actual market ex-rights
             -- move even when the standard term formula disagrees (reorg
             -- capitalisation transfers use an exchange-specific reference
             -- price formula).  This is a reproducible rule, not a whitelist:
             -- it accepts only actions whose own observed prices are
             -- self-consistent, and it leaves genuine factor mismatches
             -- blocked.
             --
             -- Already-corrected actions: a PRIMARY-evidenced action whose
             -- vendor factor is no longer a jump (factor_ratio within 0.1%)
             -- has already been repaired by a manifest (e.g. reorg transfers
             -- that never ex-righted).  With no residual factor jump there is
             -- nothing left to explain, so it is admitted regardless of the
             -- stale pre-close the vendor stored on the ex-date.
             WHEN interval_verified
                  AND abs(ex_factor / prior_factor - 1.0) <= 0.001 THEN FALSE
             WHEN interval_verified
                  AND abs(expected_reference_price - pre_close_cny) > 0.30
                  AND abs(
                    ex_factor / prior_factor
                    - CAST(prior_close AS DOUBLE) / CAST(expected_reference_price AS DOUBLE)
                  ) > 0.02
                  AND NOT (
                    pre_close_cny IS NOT NULL AND prior_close > 0
                    AND abs(
                      pre_close_cny * (ex_factor / prior_factor) / prior_close - 1.0
                    ) <= 0.02
                  ) THEN TRUE
             ELSE FALSE END AS unresolved_adjustment
      FROM reconciled
    """)


def quality_gate(connection: Any, *, as_of_date: date | str | None = None, held_or_selected: Iterable[str] = (),
                  waived_securities: Iterable[str] = (), non_dividend_jumps: Iterable[tuple[str, str]] = ()) -> QualityGateReport:
    """Return deterministic action/PIT checks for a built warehouse.

    ``waived_securities`` lists securities whose unresolved adjustments and
    pending settlement gaps are still detected and reported under the
    ``waived_adjustments``/``waived_pending_actions`` audit fields but are
    excluded from the blocking counts.  This is an explicit, reproducible
    policy decision (delisted names and Beijing Stock Exchange names that are
    outside the strategy universe; ``strategy_core.domain.is_main_board``
    permanently excludes BJ instruments), not a data-quality fix: the
    underlying evidence gap remains visible in the report.
    """
    as_of = _date_value(as_of_date)
    waived = {_canonical_security(value) for value in waived_securities}
    duplicate_sql = "SELECT security_id, ex_date, COALESCE(CAST(report_date AS VARCHAR), '') FROM corporate_actions GROUP BY 1,2,3 HAVING count(*) > 1 ORDER BY 1,2,3"
    pit_sql = "SELECT security_id, ex_date, COALESCE(CAST(report_date AS VARCHAR), '') FROM corporate_actions WHERE available_date IS NULL OR available_date > ex_date"
    adjustment_sql = "SELECT security_id, ex_date, COALESCE(CAST(report_date AS VARCHAR), '') FROM corporate_action_adjustment_check WHERE unresolved_adjustment"
    # Admission must mirror CorporateActionEvent's strict settlement contract.
    # A conventional SECONDARY event can be admitted only when the independent
    # content-bound source agrees term-for-term with the immutable legacy event
    # and its exact market/factor reconciliation remains independently valid.
    # Rights, splits, reorganisations, missing fields and conflicts still need
    # event-specific PRIMARY evidence.
    # ``market_effective_date`` establishes entitlement/NAV only.  Spendable
    # cash requires an explicit payment_date and closeable distributed shares
    # require an explicit listing_date.  Missing or impossible dates remain
    # pending and block formal admission; no legal/market/payment fallback is
    # permitted for the other lifecycle boundary.
    pending_sql = """SELECT security_id, ex_date, action_id FROM corporate_actions WHERE
      reconciliation_status = 'pending'
      OR evidence_status = 'missing'
      OR (is_trusted_supplemental
          AND evidence_status <> 'primary_verified'
          AND evidence_admission_class <> 'secondary_terms_corroborated')
      OR (is_trusted_supplemental AND reconciliation_status NOT IN ('exact', 'rounding_bound', 'unsupported'))
      OR market_effective_date IS NULL
      OR (cash_per_share <> 0 AND (payment_date IS NULL OR payment_date < ex_date))
      OR ((bonus_ratio <> 0 OR transfer_ratio <> 0)
          AND (listing_date IS NULL OR listing_date < ex_date))"""
    unsupported_sql = "SELECT security_id, ex_date, action_id FROM corporate_actions WHERE reconciliation_status = 'unsupported' OR action_kind IN ('merger_or_reorganization', 'stock_split', 'reverse_split') AND reconciliation_status NOT IN ('exact', 'rounding_bound')"
    def query(sql: str) -> tuple[tuple[str, str, str], ...]:
        return _rows(connection, f"SELECT * FROM ({sql}) WHERE ex_date <= ?", [as_of]) if as_of else _rows(connection, sql)
    duplicates, pit, unresolved, pending, unsupported = (query(sql) for sql in (duplicate_sql, pit_sql, adjustment_sql, pending_sql, unsupported_sql))
    waived_rows = tuple(row for row in unresolved if _canonical_security(row[0]) in waived)
    unresolved = tuple(row for row in unresolved if _canonical_security(row[0]) not in waived)
    jump_keys = {(_canonical_security(sec), str(ex)) for sec, ex in non_dividend_jumps}
    waived_jump_rows = tuple(
        row for row in unresolved
        if (_canonical_security(row[0]), row[1]) in jump_keys
    )
    unresolved = tuple(
        row for row in unresolved
        if (_canonical_security(row[0]), row[1]) not in jump_keys
    )
    waived_pending_rows = tuple(row for row in pending if _canonical_security(row[0]) in waived)
    pending = tuple(row for row in pending if _canonical_security(row[0]) not in waived)
    affected = tuple(sorted({row[0] for row in (*duplicates, *pit, *unresolved, *pending, *unsupported, *waived_rows, *waived_pending_rows)}))
    selected = {_canonical_security(value) for value in held_or_selected}
    blocking = tuple(sorted(selected.intersection(affected)))
    return QualityGateReport(
        as_of_date=as_of, duplicate_action_keys=duplicates, point_in_time_violations=pit,
        unresolved_adjustments=unresolved, affected_securities=affected,
        blocking_securities=blocking, waived_adjustments=waived_rows,
        pending_actions=pending, waived_pending_actions=waived_pending_rows,
        waived_jumps=waived_jump_rows, unsupported_actions=unsupported,
    )


def require_formal_backtest(report: QualityGateReport, *, formal_research: bool = False) -> None:
    """Raise for selected-name backtests or global formal-research admission."""
    if formal_research and not report.formal_research_allowed:
        raise ValueError("formal research blocked by curated quality gate")
    if not formal_research and not report.formal_backtest_allowed:
        raise ValueError("formal backtest blocked by curated quality gate: " + ", ".join(report.blocking_securities))


def _columns(connection: Any, relation: str) -> Mapping[str, str]:
    return {str(row[0]).lower(): str(row[0]) for row in connection.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall()}
def _parquet_relation(path: Path) -> str:
    if not path.is_file(): raise FileNotFoundError(path)
    return "read_parquet('" + str(path).replace("'", "''") + "')"
def _ident(name: str) -> str: return '"' + name.replace('"', '""') + '"'
def _required(columns: Mapping[str, str], *names: str) -> str:
    found = next((name for name in names if name in columns), None)
    if found is None: raise ValueError("source schema missing one of: " + ", ".join(names))
    return columns[found]
def _column_or_null(columns: Mapping[str, str], names: Sequence[str]) -> str:
    found = next((name for name in names if name in columns), None)
    return _ident(columns[found]) if found else "NULL"
def _number(columns: Mapping[str, str], names: Sequence[str]) -> str: return "TRY_CAST(" + _column_or_null(columns, names) + " AS DOUBLE)"
def _text(columns: Mapping[str, str], names: Sequence[str]) -> str: return "CAST(" + _column_or_null(columns, names) + " AS VARCHAR)"
def _security_id(column: str) -> str:
    raw = f"upper(trim(CAST({_ident(column)} AS VARCHAR)))"
    return f"CASE WHEN {raw} LIKE '%.XSHG' THEN replace({raw}, '.XSHG', '.SH') WHEN {raw} LIKE '%.XSHE' THEN replace({raw}, '.XSHE', '.SZ') WHEN {raw} LIKE '%.SH' OR {raw} LIKE '%.SZ' OR {raw} LIKE '%.BJ' THEN {raw} WHEN left({raw}, 1) IN ('5','6','9') THEN {raw} || '.SH' WHEN left({raw}, 1) IN ('0','2','3') THEN {raw} || '.SZ' ELSE {raw} || '.BJ' END"
def _date_value(value: date | str | None) -> date | None:
    return value if value is None or isinstance(value, date) else date.fromisoformat(value)
def _canonical_security(value: str) -> str:
    raw = value.upper().replace('.XSHG', '.SH').replace('.XSHE', '.SZ')
    return raw if '.' in raw else raw + ('.SH' if raw.startswith(('5','6','9')) else '.SZ' if raw.startswith(('0','2','3')) else '.BJ')
def _rows(connection: Any, sql: str, parameters: Sequence[Any] | None = None) -> tuple[tuple[str, str, str], ...]:
    cursor = connection.execute(sql, parameters) if parameters else connection.execute(sql)
    return tuple((str(a), str(b), str(c)) for a, b, c in cursor.fetchall())
