"""Gold transformation service for per-symbol model-ready datasets."""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from application.dataset_contracts import (
    HISTORY_FULL_GOLD_REQUIREMENTS,
    SILVER_HISTORICAL_PREDICTION_FEATURE_COLUMNS,
    gold_dataset_contract,
    supported_gold_dataset_ids,
)
from application.services import (
    feature_metadata_service,
    feature_plot_service,
    gold_audit,
    gold_frames,
    gold_publication,
    gold_versioning,
)
from application.services.gold_incremental_planner import plan_gold_m1_incremental_months
from application.services.gold_input_fingerprint import gold_input_artifact_fingerprints, gold_input_fingerprint

_feature_hash = feature_metadata_service.feature_hash
_feature_metadata = feature_metadata_service.feature_metadata
_write_feature_distribution_plot = feature_plot_service.write_feature_distribution_plot

SUPPORTED_GOLD_DATASET_IDS = set(supported_gold_dataset_ids())
GOLD_RETENTION_KEEP_VERSIONS = 3
HISTORY_FULL_HISTORY_SOURCE_COLUMNS = (
    "timestamp_m1",
    "exchange",
    "symbol",
    "spot_ohlcv_open_price",
    "spot_ohlcv_high_price",
    "spot_ohlcv_low_price",
    "spot_ohlcv_close_price",
    "spot_ohlcv_volume",
    "spot_ohlcv_quote_volume",
    "spot_ohlcv_trade_count",
    "perp_open_price",
    "perp_high_price",
    "perp_low_price",
    "perp_close_price",
    "perp_volume",
    "perp_quote_volume",
    "perp_trade_count",
    "funding_rate_last_known",
    "funding_observed_at",
    "minutes_since_funding",
    "is_funding_observation_minute",
    "funding_data_available",
    "open_interest_open_interest",
    "open_interest_is_observed",
    "open_interest_is_ffill",
    "minutes_since_open_interest_observation",
    "open_interest_observation_lag_sec",
    "open_interest_source_timestamp",
    "perps_trades_open_price",
    "perps_trades_high_price",
    "perps_trades_low_price",
    "perps_trades_close_price",
    "perps_trades_volume",
    "perps_trades_quote_volume",
    "perps_trades_trade_count",
    "perps_trades_buy_volume",
    "perps_trades_sell_volume",
    "perps_trades_buy_trade_count",
    "perps_trades_sell_trade_count",
    "perps_trades_buy_volume_share",
    "options_trades_open_price",
    "options_trades_high_price",
    "options_trades_low_price",
    "options_trades_close_price",
    "options_trades_volume",
    "options_trades_quote_volume",
    "options_trades_trade_count",
    "options_trades_buy_volume",
    "options_trades_sell_volume",
    "options_trades_buy_trade_count",
    "options_trades_sell_trade_count",
    "options_trades_buy_volume_share",
)
EXTENDED_HISTORY_FULL_HISTORY_SOURCE_COLUMNS = (
    *HISTORY_FULL_HISTORY_SOURCE_COLUMNS,
    *SILVER_HISTORICAL_PREDICTION_FEATURE_COLUMNS[3:],
)
_parse_semver = gold_versioning.parse_semver
_format_semver = gold_versioning.format_semver
_bump_semver = gold_versioning.bump_semver
_latest_manifest_for_dataset = gold_versioning.latest_manifest_for_dataset
_extract_feature_set_version = gold_versioning.extract_feature_set_version
_prune_gold_versions = gold_versioning.prune_gold_versions
_prune_gold_artifacts = gold_versioning.prune_gold_artifacts
_contract_bump_level = gold_versioning.contract_bump_level


def validate_gold_retention_keep_versions(keep_last_versions: int) -> int:
    """Return the fixed Gold retention window or fail on unsupported values."""

    if keep_last_versions != GOLD_RETENTION_KEEP_VERSIONS:
        raise ValueError(
            "--retention-keep-versions is fixed at "
            f"{GOLD_RETENTION_KEEP_VERSIONS} versions; received {keep_last_versions}"
        )
    return GOLD_RETENTION_KEEP_VERSIONS


def _retention_keep_versions_for_dataset(dataset_id: str, keep_last_versions: int) -> int:
    """Return the artifact retention count appropriate for a Gold dataset lineage."""

    return keep_last_versions


def _select_history_full_canonical_columns(merged: Any) -> Any:
    """Keep only canonical history-full columns owned by this repository."""

    return merged.select(list(HISTORY_FULL_HISTORY_SOURCE_COLUMNS))


def _select_extended_history_full_columns(merged: Any) -> Any:
    """Keep canonical history-full columns plus extended history-derived features."""

    return merged.select(list(EXTENDED_HISTORY_FULL_HISTORY_SOURCE_COLUMNS))


def _require_polars() -> Any:
    return gold_frames.require_polars()


@dataclass(frozen=True)
class GoldBuildReport:
    """Aggregated gold build report for one symbol."""

    exchange: str
    symbol: str
    rows_out: int
    columns: list[str]
    min_timestamp: str | None
    max_timestamp: str | None
    parquet_path: str
    manifest_path: str | None
    plot_path: str | None
    hash_string: str
    dataset_id: str
    dataset_version: str
    feature_set_hash: str
    source_data_hash: str
    git_commit_hash: str
    version_bump_level: str
    version_bump_reason: str
    previous_version: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "exchange": self.exchange,
            "symbol": self.symbol,
            "rows_out": self.rows_out,
            "columns": self.columns,
            "min_timestamp": self.min_timestamp,
            "max_timestamp": self.max_timestamp,
            "parquet_path": self.parquet_path,
            "manifest_path": self.manifest_path,
            "plot_path": self.plot_path,
            "hash_string": self.hash_string,
            "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version,
            "feature_set_hash": self.feature_set_hash,
            "source_data_hash": self.source_data_hash,
            "git_commit_hash": self.git_commit_hash,
            "version_bump_level": self.version_bump_level,
            "version_bump_reason": self.version_bump_reason,
            "previous_version": self.previous_version,
        }


def _existing_gold_report_if_unchanged(
    *,
    parquet_path: Path,
    manifest_path: Path,
    plot_path: Path,
    input_fingerprint: str,
    feature_set_hash: str,
    source_data_hash: str,
) -> GoldBuildReport | None:
    """Return the published report when its validated input identity is unchanged.

    The manifest is checked together with the parquet path because an interrupted old
    build may leave an unreferenced parquet behind.  Such a file is never a cache hit.
    """

    if not parquet_path.is_file() or not manifest_path.is_file():
        return None
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if (
        payload.get("input_fingerprint") != input_fingerprint
        or payload.get("feature_set_hash") != feature_set_hash
        or payload.get("source_data_hash") != source_data_hash
    ):
        return None
    try:
        _require_polars().read_parquet(str(parquet_path), n_rows=1)
    except Exception:
        # A matching manifest alone is insufficient: corrupted parquet must be rebuilt.
        return None
    columns = payload.get("columns")
    rows_out = payload.get("rows_out")
    if not isinstance(columns, list) or not isinstance(rows_out, int):
        return None
    return GoldBuildReport(
        exchange=str(payload.get("exchange", "")),
        symbol=str(payload.get("symbol", "")),
        rows_out=rows_out,
        columns=[str(column) for column in columns],
        min_timestamp=str(payload["min_timestamp"]) if payload.get("min_timestamp") is not None else None,
        max_timestamp=str(payload["max_timestamp"]) if payload.get("max_timestamp") is not None else None,
        parquet_path=str(parquet_path.resolve()),
        manifest_path=str(manifest_path.resolve()),
        plot_path=str(plot_path.resolve()) if plot_path.is_file() else None,
        hash_string=f"{feature_set_hash}_{source_data_hash}",
        dataset_id=str(payload.get("dataset_id", "")),
        dataset_version=str(payload.get("dataset_version", "")),
        feature_set_hash=feature_set_hash,
        source_data_hash=source_data_hash,
        git_commit_hash=str(payload.get("git_commit_hash", "")),
        version_bump_level="none",
        version_bump_reason="unchanged_input",
        previous_version=str(payload["previous_version"]) if payload.get("previous_version") is not None else None,
    )


def _unchanged_gold_report_from_manifest(
    *,
    gold_root: Path,
    exchange: str,
    symbol: str,
    dataset_id: str,
    input_fingerprint: str,
    manifest_payload: dict[str, object] | None,
    expected_dataset_version: str | None,
) -> GoldBuildReport | None:
    """Resolve a valid unchanged Gold artifact before expensive frame preparation."""

    if manifest_payload is None or manifest_payload.get("input_fingerprint") != input_fingerprint:
        return None
    if expected_dataset_version is not None and manifest_payload.get("dataset_version") != expected_dataset_version:
        return None
    feature_set_hash = manifest_payload.get("feature_set_hash")
    source_data_hash = manifest_payload.get("source_data_hash")
    dataset_version = manifest_payload.get("dataset_version")
    if (
        not isinstance(feature_set_hash, str)
        or not feature_set_hash
        or not isinstance(source_data_hash, str)
        or not source_data_hash
        or not isinstance(dataset_version, str)
        or not dataset_version
    ):
        return None
    symbol_file = symbol.replace("-", "_")
    artifact_dir = (
        gold_root
        / f"dataset_id={dataset_id}"
        / "dataset_type=gold_symbol_dataset"
        / f"feature_set_version={dataset_version}"
        / f"exchange={exchange}"
        / f"symbol={symbol}"
    )
    stem = f"{symbol_file}_GOLD_{feature_set_hash}_{source_data_hash}"
    return _existing_gold_report_if_unchanged(
        parquet_path=artifact_dir / f"{stem}.parquet",
        manifest_path=artifact_dir / f"{stem}.json",
        plot_path=artifact_dir / f"{stem}.png",
        input_fingerprint=input_fingerprint,
        feature_set_hash=feature_set_hash,
        source_data_hash=source_data_hash,
    )


def _iso_utc(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _today_utc_date() -> str:
    """Return current UTC calendar date as YYYY-MM-DD."""

    return datetime.now(UTC).strftime("%Y-%m-%d")


def _git_commit_hash() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        return out or "nogit"
    except Exception:
        return "nogit"


def normalize_symbol(value: str) -> str:
    """Normalize to canonical base asset symbol used across the repo (e.g. BTC, ETH, SOL)."""

    return gold_frames.normalize_symbol(value)


def discover_gold_symbols(silver_root: str, exchange: str) -> list[str]:
    """Discover symbols that have at least one required silver dataset."""

    required = [requirement.as_pair() for requirement in HISTORY_FULL_GOLD_REQUIREMENTS]
    by_dataset: list[set[str]] = []
    for dataset_type, timeframe in required:
        by_dataset.append(
            _discover_symbols_for_dataset(
                silver_root=silver_root,
                exchange=exchange,
                dataset_type=dataset_type,
                timeframe=timeframe,
            )
        )
    if not by_dataset:
        return []
    return sorted({normalize_symbol(item) for item in set.intersection(*by_dataset)})


def discover_gold_symbols_for_dataset(silver_root: str, exchange: str, dataset_id: str) -> list[str]:
    """Discover symbols for one specific gold dataset requirement set."""

    required = _dataset_requirements(dataset_id)
    by_dataset: list[set[str]] = []
    for dataset_type, timeframe in required:
        by_dataset.append(
            _discover_symbols_for_dataset(
                silver_root=silver_root,
                exchange=exchange,
                dataset_type=dataset_type,
                timeframe=timeframe,
            )
        )
    if not by_dataset:
        return []
    return sorted({normalize_symbol(item) for item in set.intersection(*by_dataset)})


def _discover_symbols_for_dataset(
    *,
    silver_root: str,
    exchange: str,
    dataset_type: str,
    timeframe: str,
) -> set[str]:
    """Discover normalized symbols available for one silver dataset/timeframe."""

    return gold_frames.discover_symbols_for_dataset(
        silver_root=silver_root,
        exchange=exchange,
        dataset_type=dataset_type,
        timeframe=timeframe,
    )


def _dataset_requirements(dataset_id: str) -> list[tuple[str, str]]:
    return [requirement.as_pair() for requirement in gold_dataset_contract(dataset_id).requirements]


def _dataset_optional_requirements(dataset_id: str) -> list[tuple[str, str]]:
    return [requirement.as_pair() for requirement in gold_dataset_contract(dataset_id).optional_requirements]


def _read_dataset_frame(
    *,
    silver_root: str,
    exchange: str,
    symbol: str,
    dataset_type: str,
    timeframe: str,
) -> Any:
    return gold_frames.read_dataset_frame(
        silver_root=silver_root,
        exchange=exchange,
        symbol=symbol,
        dataset_type=dataset_type,
        timeframe=timeframe,
    )


def _prepare_spot_ohlcv_or_perp(pl: Any, frame: Any, prefix: str, symbol: str) -> Any:
    return gold_frames.prepare_spot_ohlcv_or_perp(pl, frame, prefix, symbol)


def _prepare_open_interest(pl: Any, frame: Any, symbol: str) -> Any:
    return gold_frames.prepare_open_interest(pl, frame, symbol)


def _prepare_funding(pl: Any, frame: Any, symbol: str) -> Any:
    return gold_frames.prepare_funding(pl, frame, symbol)


def _prepare_trades(pl: Any, frame: Any, symbol: str) -> Any:
    return gold_frames.prepare_trades(pl, frame, symbol)


def _prepare_options_trades(pl: Any, frame: Any, symbol: str) -> Any:
    return gold_frames.prepare_options_trades(pl, frame, symbol)


def _prepare_volatility_index_data(pl: Any, frame: Any, symbol: str) -> Any:
    return gold_frames.prepare_volatility_index_data(pl, frame, symbol)


def _prepare_dataset_frame(pl: Any, dataset_type: str, frame: Any, symbol: str) -> Any:
    return gold_frames.prepare_dataset_frame(pl, dataset_type, frame, symbol)


def _optional_feature_schema(pl: Any, dataset_type: str) -> list[tuple[str, Any]]:
    return gold_frames.optional_feature_schema(pl, dataset_type)


def _feature_lookback_minutes(dataset_id: str) -> int:
    """Return the longest trailing Gold feature dependency for incremental M1 planning."""

    del dataset_id
    return 0


def _build_minute_grid(pl: Any, prepared: list[Any], exchange: str, symbol: str) -> Any:
    return gold_frames.build_minute_grid(pl, prepared, exchange, symbol)


def _json_payload_hash(payload: dict[str, object]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _feature_source_dataset(column_name: str) -> str:
    return feature_metadata_service.feature_source_dataset(column_name)


def _time_span_coverage(frame: Any) -> tuple[datetime | None, datetime | None, int | None, int | None, float | None]:
    pl = _require_polars()
    return gold_audit.time_span_coverage(pl, frame)


def _source_dataset_summary(pl: Any, raw_by_dataset: dict[str, Any]) -> dict[str, dict[str, object]]:
    return gold_audit.source_dataset_summary(pl, raw_by_dataset)


def _optional_source_availability(
    pl: Any,
    optional_requirements: list[tuple[str, str]],
    raw_by_dataset: dict[str, Any],
    prepared_by_dataset: dict[str, Any],
    required_grid: Any,
) -> dict[str, dict[str, object]]:
    return gold_audit.optional_source_availability(
        pl,
        optional_requirements,
        raw_by_dataset,
        prepared_by_dataset,
        required_grid,
    )


def _missing_value_audit(pl: Any, frame: Any) -> tuple[dict[str, int], int]:
    return gold_audit.missing_value_audit(pl, frame)


def build_gold_for_symbol(
    *,
    silver_root: str,
    gold_root: str,
    exchange: str,
    symbol: str,
    dataset_id: str = "gold.history.full.m1",
    dataset_version: str = "v1.0.0",
    auto_version: bool = False,
    version_base: str = "v1.0.0",
    plot: bool = False,
    keep_last_versions: int = 3,
) -> GoldBuildReport:
    """Build one Gold Parquet dataset and manifest for a symbol."""

    keep_last_versions = validate_gold_retention_keep_versions(keep_last_versions)
    pl = _require_polars()
    symbol = normalize_symbol(symbol)
    required = _dataset_requirements(dataset_id)
    optional = _dataset_optional_requirements(dataset_id)
    required_artifacts = {
        dataset_type: gold_frames.dataset_artifact_paths(
            silver_root=silver_root,
            exchange=exchange,
            symbol=symbol,
            dataset_type=dataset_type,
            timeframe=timeframe,
        )
        for dataset_type, timeframe in required
    }
    optional_artifacts = {
        dataset_type: gold_frames.dataset_artifact_paths(
            silver_root=silver_root,
            exchange=exchange,
            symbol=symbol,
            dataset_type=dataset_type,
            timeframe=timeframe,
        )
        for dataset_type, timeframe in optional
    }
    for dataset_type, _timeframe in required:
        if not required_artifacts[dataset_type]:
            # Preserve the established Gold error contract while failing before any
            # fingerprint or partial artifact can make a missing source look valid.
            raise ValueError(f"Missing silver dataset for symbol={symbol}: {dataset_type}")
    feature_configuration: dict[str, object] = {}
    input_fingerprint = gold_input_fingerprint(
        root=Path(silver_root),
        required_files=required_artifacts,
        optional_files=optional_artifacts,
        dataset_id=dataset_id,
        contract_version="gold-input/v1",
        feature_configuration=feature_configuration,
    )
    input_artifact_fingerprints = gold_input_artifact_fingerprints(
        root=Path(silver_root),
        required_files=required_artifacts,
        optional_files=optional_artifacts,
    )
    prior_manifest_for_plan = _latest_manifest_for_dataset(Path(gold_root), exchange, symbol, dataset_id)
    unchanged_report = _unchanged_gold_report_from_manifest(
        gold_root=Path(gold_root),
        exchange=exchange,
        symbol=symbol,
        dataset_id=dataset_id,
        input_fingerprint=input_fingerprint,
        manifest_payload=prior_manifest_for_plan,
        expected_dataset_version=None if auto_version else dataset_version,
    )
    if unchanged_report is not None:
        return unchanged_report
    prior_artifact_fingerprints = (
        prior_manifest_for_plan.get("input_artifact_fingerprints")
        if isinstance(prior_manifest_for_plan, dict)
        else None
    )
    previous_artifact_fingerprints: dict[str, str] | None = None
    if isinstance(prior_artifact_fingerprints, dict) and all(
        isinstance(key, str) and isinstance(value, str) for key, value in prior_artifact_fingerprints.items()
    ):
        previous_artifact_fingerprints = {str(key): str(value) for key, value in prior_artifact_fingerprints.items()}
    incremental_m1_plan = plan_gold_m1_incremental_months(
        current_artifacts=input_artifact_fingerprints,
        previous_artifacts=previous_artifact_fingerprints,
        feature_lookback_minutes=_feature_lookback_minutes(dataset_id),
    )
    raw_by_dataset: dict[str, Any] = {}
    required_prepared_by_dataset: list[tuple[str, Any]] = []
    for dataset_type, timeframe in required:
        raw_by_dataset[dataset_type] = _read_dataset_frame(
            silver_root=silver_root,
            exchange=exchange,
            symbol=symbol,
            dataset_type=dataset_type,
            timeframe=timeframe,
        )

    for dataset_type, _timeframe in required:
        required_prepared_by_dataset.append(
            (dataset_type, _prepare_dataset_frame(pl, dataset_type, raw_by_dataset[dataset_type], symbol))
        )
    if not required_prepared_by_dataset:
        raise ValueError(f"No prepared datasets for symbol={symbol} dataset_id={dataset_id}")
    key_cols = ["timestamp_m1", "exchange", "symbol"]
    grid_prepared = [frame for _dataset_type, frame in required_prepared_by_dataset]
    if not grid_prepared:
        grid_prepared = [frame for _dataset_type, frame in required_prepared_by_dataset]
    merged = _build_minute_grid(pl, grid_prepared, exchange, symbol)
    for _dataset_type, frame in required_prepared_by_dataset:
        merged = merged.join(frame, on=key_cols, how="left", coalesce=True)
    required_grid = merged.select(key_cols)

    optional_prepared_by_dataset: dict[str, Any] = {}
    for dataset_type, timeframe in optional:
        available_symbols = _discover_symbols_for_dataset(
            silver_root=silver_root,
            exchange=exchange,
            dataset_type=dataset_type,
            timeframe=timeframe,
        )
        if symbol in available_symbols:
            optional_raw = _read_dataset_frame(
                silver_root=silver_root,
                exchange=exchange,
                symbol=symbol,
                dataset_type=dataset_type,
                timeframe=timeframe,
            )
            raw_by_dataset[dataset_type] = optional_raw
            optional_prepared = _prepare_dataset_frame(pl, dataset_type, optional_raw, symbol)
            optional_prepared_by_dataset[dataset_type] = optional_prepared
            merged = merged.join(optional_prepared, on=key_cols, how="left", coalesce=True)
        else:
            merged = merged.with_columns(
                [
                    pl.lit(None, dtype=dtype).alias(column)
                    for column, dtype in _optional_feature_schema(pl, dataset_type)
                ]
            )
    if dataset_id == "gold.history.full.m1":
        merged = _select_history_full_canonical_columns(merged)
    elif dataset_id == "gold.history.extended.m1":
        merged = _select_extended_history_full_columns(merged)
    if merged.height == 0:
        raise ValueError(f"Gold build produced zero rows for symbol={symbol} dataset_id={dataset_id}")

    cols = merged.columns
    min_ts, max_ts, expected_minutes, missing_minutes, observed_coverage_ratio = _time_span_coverage(merged)
    source_silver_datasets = _source_dataset_summary(pl, raw_by_dataset)
    optional_source_availability = _optional_source_availability(
        pl,
        optional,
        raw_by_dataset,
        optional_prepared_by_dataset,
        required_grid,
    )
    for dataset_type, _timeframe in optional:
        source_summary = source_silver_datasets.setdefault(
            dataset_type,
            {"columns": [], "rows": 0, "source_symbols": []},
        )
        source_summary["available"] = bool(optional_source_availability[dataset_type]["available"])
    source_data_hash = _json_payload_hash(
        {
            "input_fingerprint": input_fingerprint,
            "source_silver_datasets": source_silver_datasets,
            "optional_source_availability": optional_source_availability,
        }
    )
    configured_source_keys = [
        f"{dataset_type}_1m" if dataset_type in {"spot_ohlcv", "perps_ohlcv"} else dataset_type
        for dataset_type, _timeframe in [*required, *optional]
    ]
    contract_signature: dict[str, object] = {
        "columns": cols,
        "join_policy": (
            "required_minute_grid_left_join_optional_nullable" if optional else "minute_grid_left_join_coalesce"
        ),
        "source_dataset_keys": sorted(configured_source_keys),
    }
    missing_by_column, missing_total = _missing_value_audit(pl, merged)
    feature_set_hash = _json_payload_hash(
        {
            "dataset_id": dataset_id,
            "contract_signature": contract_signature,
        }
    )
    git_hash = _git_commit_hash()
    git_short = git_hash[:8] if git_hash != "nogit" else "nogit"
    root = Path(gold_root)
    root.mkdir(parents=True, exist_ok=True)
    resolved_version = dataset_version
    previous_version: str | None = None
    version_bump_level = "manual"
    version_bump_reason = "manual_version"
    if auto_version:
        _parse_semver(version_base)
        previous_manifest = _latest_manifest_for_dataset(root, exchange, symbol, dataset_id)
        if previous_manifest is None:
            resolved_version = version_base
            version_bump_level = "initial"
            version_bump_reason = "no_previous_manifest"
        else:
            previous_version_value = previous_manifest.get("dataset_version")
            previous_version = str(previous_version_value) if isinstance(previous_version_value, str) else version_base
            _parse_semver(previous_version)
            bump_level, bump_reason = _contract_bump_level(
                previous_manifest,
                contract_signature,
                previous_source_data_hash=str(previous_manifest.get("source_data_hash", "")),
                current_source_data_hash=source_data_hash,
            )
            resolved_version = _bump_semver(previous_version, bump_level)
            version_bump_level = bump_level
            version_bump_reason = bump_reason
    else:
        _parse_semver(dataset_version)

    build_id = f"{feature_set_hash}_{source_data_hash}_{git_short}"

    manifest_payload = {
        "dataset": "gold_symbol_dataset",
        "dataset_id": dataset_id,
        "dataset_version": resolved_version,
        "feature_set_hash": feature_set_hash,
        "source_data_hash": source_data_hash,
        "input_fingerprint": input_fingerprint,
        "input_artifact_fingerprints": input_artifact_fingerprints,
        "incremental_m1_plan": {
            "changed_months": list(incremental_m1_plan.changed_months),
            "rebuild_months": list(incremental_m1_plan.rebuild_months),
            "feature_lookback_minutes": incremental_m1_plan.feature_lookback_minutes,
        },
        "git_commit_hash": git_hash,
        "build_id": build_id,
        "contract_signature": contract_signature,
        "version_bump_level": version_bump_level,
        "version_bump_reason": version_bump_reason,
        "previous_version": previous_version,
        "origin_repository": "crypto-loader",
        "exchange": exchange,
        "symbol": symbol,
        "build_date_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "column_hash": _feature_hash(cols),
        "rows_out": merged.height,
        "columns": cols,
        "min_timestamp": _iso_utc(min_ts if isinstance(min_ts, datetime) else None),
        "max_timestamp": _iso_utc(max_ts if isinstance(max_ts, datetime) else None),
        "expected_minutes_in_span": expected_minutes,
        "missing_minutes_in_span": missing_minutes,
        "observed_row_coverage_ratio": observed_coverage_ratio,
        "missing_value_count_total": missing_total,
        "missing_value_count_by_column": missing_by_column,
        "source_silver_datasets": source_silver_datasets,
        "required_source_datasets": [dataset_type for dataset_type, _timeframe in required],
        "optional_source_datasets": [dataset_type for dataset_type, _timeframe in optional],
        "optional_source_availability": optional_source_availability,
        "feature_metadata": _feature_metadata(pl, merged, exchange),
    }
    hash_string = f"{feature_set_hash}_{source_data_hash}"
    feature_set_version = resolved_version
    symbol_file = symbol.replace("-", "_")
    stem = f"{symbol_file}_GOLD_{hash_string}"
    artifact_dir = (
        root
        / f"dataset_id={dataset_id}"
        / "dataset_type=gold_symbol_dataset"
        / f"feature_set_version={feature_set_version}"
        / f"exchange={exchange}"
        / f"symbol={symbol}"
    )
    parquet_path = artifact_dir / f"{stem}.parquet"
    # Gold policy: always emit plot + manifest for every dataset artifact.
    _ = plot
    plot_path = artifact_dir / f"{stem}.png"
    manifest_path = artifact_dir / f"{stem}.json"
    unchanged_report = _existing_gold_report_if_unchanged(
        parquet_path=parquet_path,
        manifest_path=manifest_path,
        plot_path=plot_path,
        input_fingerprint=input_fingerprint,
        feature_set_hash=feature_set_hash,
        source_data_hash=source_data_hash,
    )
    if unchanged_report is not None:
        return unchanged_report
    artifact_dir.mkdir(parents=True, exist_ok=True)
    written_plot = _write_feature_distribution_plot(merged, plot_path, normalize_y=False) if plot else None
    manifest_payload["plot_generated"] = written_plot is not None
    gold_publication.publish_gold_artifact_atomically(
        frame=merged,
        parquet_path=parquet_path,
        manifest_path=manifest_path,
        manifest_payload=manifest_payload,
    )
    written_manifest: str | None = str(manifest_path.resolve())
    retention_keep_versions = _retention_keep_versions_for_dataset(dataset_id, keep_last_versions)
    _prune_gold_versions(
        gold_root=root,
        dataset_id=dataset_id,
        exchange=exchange,
        symbol=symbol,
        keep_last_versions=retention_keep_versions,
    )
    _prune_gold_artifacts(
        gold_root=root,
        dataset_id=dataset_id,
        exchange=exchange,
        symbol=symbol,
        keep_last_versions=retention_keep_versions,
    )

    return GoldBuildReport(
        exchange=exchange,
        symbol=symbol,
        rows_out=merged.height,
        columns=cols,
        min_timestamp=str(manifest_payload["min_timestamp"]) if manifest_payload["min_timestamp"] is not None else None,
        max_timestamp=str(manifest_payload["max_timestamp"]) if manifest_payload["max_timestamp"] is not None else None,
        parquet_path=str(parquet_path.resolve()),
        manifest_path=written_manifest,
        plot_path=written_plot,
        hash_string=hash_string,
        dataset_id=dataset_id,
        dataset_version=resolved_version,
        feature_set_hash=feature_set_hash,
        source_data_hash=source_data_hash,
        git_commit_hash=git_hash,
        version_bump_level=version_bump_level,
        version_bump_reason=version_bump_reason,
        previous_version=previous_version,
    )
