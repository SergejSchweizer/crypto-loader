"""Tests for Gold frame discovery, preparation, and validation helpers."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from application.dataset_contracts import GOLD_DATASET_CONTRACTS
from application.services import gold_frames

pl = pytest.importorskip("polars")


def test_normalize_symbol_and_discover_symbols_for_dataset(tmp_path: Path) -> None:
    assert gold_frames.normalize_symbol("btc/usdc") == "BTC"
    assert gold_frames.normalize_symbol("eth-perpetual") == "ETH"

    root = tmp_path / "silver"
    (root / "dataset_type=spot_ohlcv" / "exchange=deribit" / "symbol=BTC-PERPETUAL" / "timeframe=1m").mkdir(
        parents=True
    )
    (root / "dataset_type=spot_ohlcv" / "exchange=deribit" / "symbol=ETH-PERPETUAL" / "timeframe=5m").mkdir(
        parents=True
    )

    assert gold_frames.discover_symbols_for_dataset(
        silver_root=str(root),
        exchange="deribit",
        dataset_type="spot_ohlcv",
        timeframe="1m",
    ) == {"BTC"}


def test_read_dataset_frame_loads_all_matching_symbol_partitions(tmp_path: Path) -> None:
    root = tmp_path / "silver"
    symbol_root = root / "dataset_type=spot_ohlcv" / "exchange=deribit" / "symbol=BTC-PERPETUAL" / "timeframe=1m"
    symbol_root.mkdir(parents=True)
    first_file = symbol_root / "first.parquet"
    second_file = symbol_root / "second.parquet"
    pl.DataFrame(
        {
            "open_time": [
                datetime(2026, 5, 1, 0, 1, tzinfo=UTC),
                datetime(2026, 5, 1, 0, 0, tzinfo=UTC),
            ],
            "value": [2, 1],
        }
    ).write_parquet(first_file)
    pl.DataFrame(
        {
            "open_time": [datetime(2026, 5, 1, 0, 2, tzinfo=UTC)],
            "value": [3],
        }
    ).write_parquet(second_file)

    frame = gold_frames.read_dataset_frame(
        silver_root=str(root),
        exchange="deribit",
        symbol="BTC",
        dataset_type="spot_ohlcv",
        timeframe="1m",
    )

    assert frame.get_column("value").to_list() == [1, 2, 3]


def test_prepare_open_interest_accepts_current_oi_feature_aliases() -> None:
    timestamp = datetime(2026, 5, 1, 0, 0, tzinfo=UTC)
    frame = pl.DataFrame(
        {
            "timestamp_m1": [timestamp],
            "exchange": ["deribit"],
            "symbol": ["BTC-PERPETUAL"],
            "open_interest": [1000.0],
            "oi_is_observed": [True],
            "oi_is_ffill": [False],
            "minutes_since_oi_observation": [0],
            "oi_observation_lag_sec": [3],
        }
    )

    prepared = gold_frames.prepare_open_interest(pl, frame, "BTC")

    assert prepared.select(
        [
            "symbol",
            "open_interest_open_interest",
            "open_interest_is_observed",
            "open_interest_is_ffill",
            "minutes_since_open_interest_observation",
            "open_interest_observation_lag_sec",
        ]
    ).to_dicts() == [
        {
            "symbol": "BTC",
            "open_interest_open_interest": 1000.0,
            "open_interest_is_observed": True,
            "open_interest_is_ffill": False,
            "minutes_since_open_interest_observation": 0,
            "open_interest_observation_lag_sec": 3,
        }
    ]


def test_prepare_options_snapshot_aggregates_contract_rows_to_unique_minutes() -> None:
    """Raw live option contracts must not multiply the Gold minute-grid join."""

    timestamp = datetime(2026, 5, 1, 0, 0, tzinfo=UTC)
    frame = pl.DataFrame(
        {
            "timestamp": [timestamp, timestamp, timestamp],
            "exchange": ["deribit"] * 3,
            "symbol": ["BTC"] * 3,
            "instrument_name": ["BTC-C", "BTC-P", "BTC-C"],
            "implied_volatility": [0.50, 0.60, 0.55],
            "mark_price": [1.0, 1.1, 1.2],
            "bid_price": [0.9, None, 1.1],
            "ask_price": [1.1, None, 1.3],
            "ingested_at": [
                timestamp + timedelta(seconds=1),
                timestamp + timedelta(seconds=2),
                timestamp + timedelta(seconds=3),
            ],
        }
    )

    prepared = gold_frames.prepare_options_snapshot(pl, frame, "BTC")

    assert prepared.height == 1
    assert prepared["options_surface_contract_count"].to_list() == [2]
    assert prepared["options_surface_fresh_quote_count"].to_list() == [2]
    assert prepared["options_surface_quote_coverage_ratio"].to_list() == [pytest.approx(2 / 3)]


def test_prepare_options_snapshot_keeps_latest_preaggregated_surface_row() -> None:
    """Pre-aggregated option surfaces retain their supported contract columns."""

    timestamp = datetime(2026, 5, 1, 0, 0, tzinfo=UTC)
    frame = pl.DataFrame(
        {
            "timestamp_m1": [timestamp, timestamp],
            "exchange": ["deribit", "deribit"],
            "symbol": ["BTC", "BTC"],
            "atm_iv": [0.50, 0.55],
            "options_surface_atm_iv": [0.50, 0.55],
            "options_surface_contract_count": [10, 12],
        }
    )

    prepared = gold_frames.prepare_options_snapshot(pl, frame, "BTC")

    assert prepared.to_dicts() == [
        {
            "timestamp_m1": timestamp,
            "exchange": "deribit",
            "symbol": "BTC",
            "options_surface_atm_iv": 0.55,
            "options_surface_contract_count": 12,
        }
    ]


def test_prepare_recent_trade_snapshot_deduplicates_tick_rows() -> None:
    """Multiple live executions in one minute must produce one lineage key."""

    timestamp = datetime(2026, 5, 1, 0, 0, tzinfo=UTC)
    frame = pl.DataFrame(
        {
            "trade_time": [timestamp, timestamp],
            "exchange": ["deribit", "deribit"],
            "symbol": ["BTC", "BTC"],
        }
    )

    prepared = gold_frames.prepare_recent_trade_snapshot(pl, frame, "BTC")

    assert prepared.height == 1


def test_prepare_raw_l2_snapshots_normalizes_timestamp_and_aggregates_contracts() -> None:
    """Live observed L2 schemas should be usable by Gold without feature columns."""

    timestamp = datetime(2026, 5, 1, 0, 0, tzinfo=UTC)
    common = {
        "timestamp": timestamp,
        "exchange": "deribit",
        "symbol": "BTC",
        "instrument_type": "option",
        "underlying": "BTC",
        "expiry": None,
        "strike": None,
        "option_type": None,
        "best_bid_price": 99.0,
        "best_bid_size": 5.0,
        "best_ask_price": 101.0,
        "best_ask_size": 4.0,
    }
    raw_options = pl.DataFrame(
        [
            {**common, "instrument_name": "BTC-C"},
            {**common, "instrument_name": "BTC-P"},
        ]
    )

    prepared_perps = gold_frames.prepare_perps_l2_snapshot(
        pl,
        raw_options.with_columns(pl.lit("BTC-PERPETUAL").alias("instrument_name")),
        "BTC",
    )
    prepared_options = gold_frames.prepare_options_l2_snapshot(pl, raw_options, "BTC")

    assert prepared_perps.height == 1
    assert prepared_perps["timestamp_m1"].to_list() == [timestamp]
    assert prepared_options.height == 1
    assert prepared_options["options_l2_contract_count"].to_list() == [2]


def test_prepare_feature_l2_frames_preserves_derived_market_metrics() -> None:
    """Feature-form L2 inputs should use their direct metrics instead of raw-snapshot defaults."""

    timestamp = datetime(2026, 5, 1, 0, 0, tzinfo=UTC)
    perps = pl.DataFrame(
        {
            "timestamp_m1": [timestamp],
            "exchange": ["deribit"],
            "best_bid_price": [99.0],
            "best_ask_price": [101.0],
            "mid_price": [100.0],
            "spread": [2.0],
            "top_bid_size": [5.0],
            "top_ask_size": [4.0],
            "top_of_book_imbalance": [1 / 9],
            "bid_depth_10bps": [20.0],
            "ask_depth_10bps": [18.0],
            "bid_depth_50bps": [50.0],
            "ask_depth_50bps": [48.0],
            "quote_age_seconds": [3.0],
            "quote_available": [True],
            "stale_quote": [False],
            "minutes_since_l2_observation": [0],
        }
    )
    options = pl.DataFrame(
        {
            "timestamp_m1": [timestamp, timestamp],
            "exchange": ["deribit", "deribit"],
            "instrument_name": ["BTC-C", "BTC-P"],
            "quote_available": [True, False],
            "stale_quote": [False, True],
            "spread": [1.0, 3.0],
            "top_bid_size": [5.0, 2.0],
            "top_ask_size": [4.0, 3.0],
            "bid_depth_10bps": [20.0, 10.0],
            "ask_depth_10bps": [18.0, 8.0],
            "bid_depth_50bps": [50.0, 30.0],
            "ask_depth_50bps": [48.0, 28.0],
            "quote_age_seconds": [1.0, 4.0],
        }
    )

    prepared_perps = gold_frames.prepare_perps_l2_feature(pl, perps, "BTC")
    prepared_options = gold_frames.prepare_options_l2_feature(pl, options, "BTC")

    assert prepared_perps.select("perps_l2_spread", "perps_l2_quote_available").to_dicts() == [
        {"perps_l2_spread": 2.0, "perps_l2_quote_available": True}
    ]
    assert prepared_options.select(
        "options_l2_contract_count",
        "options_l2_quote_coverage_ratio",
        "options_l2_stale_quote_ratio",
        "options_l2_median_spread",
        "options_l2_top_bid_depth",
        "options_l2_max_quote_age_seconds",
    ).to_dicts() == [
        {
            "options_l2_contract_count": 2,
            "options_l2_quote_coverage_ratio": 0.5,
            "options_l2_stale_quote_ratio": 0.5,
            "options_l2_median_spread": 2.0,
            "options_l2_top_bid_depth": 7.0,
            "options_l2_max_quote_age_seconds": 4.0,
        }
    ]


def test_prepare_dataset_frame_and_minute_grid() -> None:
    timestamps = [
        datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
        datetime(2024, 1, 1, 0, 2, tzinfo=UTC),
    ]
    raw = pl.DataFrame(
        {
            "open_time": timestamps,
            "exchange": ["deribit", "deribit"],
            "open_price": [1.0, 2.0],
            "high_price": [1.0, 2.0],
            "low_price": [1.0, 2.0],
            "close_price": [1.0, 2.0],
            "volume": [10.0, 20.0],
        }
    )

    prepared = gold_frames.prepare_dataset_frame(pl, "spot_ohlcv", raw, "BTC")
    grid = gold_frames.build_minute_grid(pl, [prepared], "deribit", "BTC")

    assert prepared.columns == [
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
    ]
    assert prepared.select(["spot_ohlcv_quote_volume", "spot_ohlcv_trade_count"]).to_dicts() == [
        {"spot_ohlcv_quote_volume": None, "spot_ohlcv_trade_count": None},
        {"spot_ohlcv_quote_volume": None, "spot_ohlcv_trade_count": None},
    ]
    assert grid.height == 3
    assert grid.get_column("symbol").to_list() == ["BTC", "BTC", "BTC"]


def test_gold_contract_requirements_have_preparation_specs() -> None:
    registered = set(gold_frames.gold_frame_preparation_specs())
    contract_sources = {
        requirement.dataset_type
        for contract in GOLD_DATASET_CONTRACTS.values()
        for requirement in (*contract.requirements, *contract.optional_requirements)
    }

    assert contract_sources <= registered


def test_gold_frame_validation_and_empty_input_paths(tmp_path: Path) -> None:
    """Frame helpers should reject incomplete inputs and report absent artifacts clearly."""

    assert gold_frames.normalize_symbol("") == ""
    assert (
        gold_frames.discover_symbols_for_dataset(
            silver_root=str(tmp_path / "missing"),
            exchange="deribit",
            dataset_type="perps_ohlcv",
            timeframe="1m",
        )
        == set()
    )
    with pytest.raises(ValueError, match="Missing silver dataset"):
        gold_frames.read_dataset_frame(
            silver_root=str(tmp_path), exchange="deribit", symbol="BTC", dataset_type="spot_ohlcv", timeframe="1m"
        )
    with pytest.raises(ValueError, match="Unsupported optional"):
        gold_frames.optional_feature_schema(pl, "unknown")
    with pytest.raises(ValueError, match="Unsupported dataset_type"):
        gold_frames.prepare_dataset_frame(pl, "unknown", pl.DataFrame(), "BTC")
    with pytest.raises(ValueError, match="No timestamp coverage"):
        gold_frames.build_minute_grid(pl, [pl.DataFrame()], "deribit", "BTC")


def test_gold_frame_optional_columns_keep_the_minute_grid_contract() -> None:
    """Optional feature defaults preserve the explicit minute-grain contract."""

    timestamp = datetime(2026, 5, 1, 0, 0, tzinfo=UTC)
    index = gold_frames.prepare_index_price(
        pl,
        pl.DataFrame({"timestamp": [timestamp], "exchange": ["deribit"], "index_price": [100.0]}),
        "BTC",
    )
    assert index.columns == [
        "timestamp_m1",
        "exchange",
        "symbol",
        "index_price",
        "index_price_is_observed",
        "minutes_since_index_price_observation",
    ]
    assert index.height == 1


def test_add_live_extended_feature_families_defaults_missing_optional_inputs() -> None:
    """Live extensions retain nullable optional fields while calculating available source ratios."""

    timestamps = [datetime(2026, 5, 1, 0, minute, tzinfo=UTC) for minute in range(2)]
    frame = pl.DataFrame(
        {
            "timestamp_m1": timestamps,
            "exchange": ["deribit"] * 2,
            "symbol": ["BTC"] * 2,
            "volatility_index_close": [100.0, 110.0],
            "volatility_index_high": [101.0, 112.0],
            "volatility_index_low": [99.0, 108.0],
            "index_price": [200.0, 220.0],
            "futures_summary_mark_price": [201.0, 224.0],
            "futures_summary_index_price": [200.0, 220.0],
            "futures_summary_open_interest": [1000.0, 1200.0],
            "futures_summary_turnover": [500.0, 600.0],
        }
    )

    enriched = gold_frames.add_live_extended_feature_families(pl, frame)

    assert enriched["live_extended_futures_basis_ratio"].to_list() == [0.005, pytest.approx(4 / 220)]
    assert enriched["live_extended_futures_open_interest_turnover_ratio"].to_list() == [2.0, 2.0]
    assert enriched["live_extended_options_surface_quote_fill_ratio"].to_list() == [None, None]
    assert enriched["live_extended_perps_l2_spread_bps"].to_list() == [None, None]
    assert enriched["live_extended_futures_mark_price_mean_15m"].to_list() == [None, 212.5]


def test_add_strategy_feature_families_keeps_market_windows_isolated() -> None:
    """Trailing strategy windows never use a prior row from another market group."""

    timestamps = [datetime(2026, 5, 1, 0, minute, tzinfo=UTC) for minute in range(3)]
    frame = pl.DataFrame(
        {
            "timestamp_m1": [*timestamps, *timestamps],
            "exchange": ["deribit"] * 6,
            "symbol": ["BTC"] * 3 + ["ETH"] * 3,
            "perp_close_price": [100.0, 110.0, 121.0, 200.0, 180.0, 162.0],
            "spot_ohlcv_close_price": [100.0, 100.0, 100.0, 200.0, 200.0, 200.0],
            "perp_volume": [2.0] * 6,
            "rv_1h": [0.5] * 6,
        }
    )

    enriched = gold_frames.add_strategy_feature_families(pl, frame)

    assert enriched.filter(pl.col("symbol") == "BTC")["strategy_momentum_log_return_1m"].to_list() == [
        None,
        pytest.approx(math.log(1.1)),
        pytest.approx(math.log(1.1)),
    ]
    assert enriched.filter(pl.col("symbol") == "ETH")["strategy_momentum_log_return_1m"].to_list()[0] is None
    assert enriched.filter(pl.col("symbol") == "BTC")["strategy_cost_turnover_notional_5m"].to_list() == [
        200.0,
        420.0,
        662.0,
    ]
    assert enriched.filter(pl.col("symbol") == "ETH")["strategy_cost_turnover_notional_5m"].to_list() == [
        400.0,
        760.0,
        1084.0,
    ]


def test_gold_target_helpers_cover_grouping_and_incomplete_future_windows() -> None:
    """Prediction helpers keep groups separate and leave incomplete horizons null."""

    rows = [
        {
            "exchange": "deribit",
            "symbol": "BTC",
            "perp_close_price": 100.0,
            "iv_minus_rv_1h": 0.1,
            "iv_rv_zscore_1d": 0.0,
            "funding_rate_last_known": 0.01,
            "rv_1h": 0.2,
        },
        {
            "exchange": "deribit",
            "symbol": "BTC",
            "perp_close_price": 101.0,
            "iv_minus_rv_1h": 0.2,
            "iv_rv_zscore_1d": 2.0,
            "funding_rate_last_known": 0.0,
            "rv_1h": 0.3,
        },
        {
            "exchange": "deribit",
            "symbol": "ETH",
            "perp_close_price": None,
            "iv_minus_rv_1h": None,
            "iv_rv_zscore_1d": None,
            "funding_rate_last_known": None,
            "rv_1h": None,
        },
    ]
    groups = gold_frames._group_target_rows(rows)
    assert [len(group) for group in groups] == [2, 1]
    output = gold_frames._prediction_target_rows(rows[:2])
    assert output[0]["target_forward_return_1h"] is None
    assert output[0]["label_regime_shift_1h"] is None
    assert gold_frames._float_or_none(True) is None
    assert gold_frames._float_or_none("1") is None
    assert gold_frames._float_or_none(2) == 2.0
    assert gold_frames._min_float([None, "bad", 3, 1]) == 1.0
    assert gold_frames._min_float([None, "bad"]) is None
    assert gold_frames._forward_log_return(100.0, 110.0) == pytest.approx(math.log(1.1))
    assert gold_frames._forward_log_return(0.0, 110.0) is None
    assert gold_frames.prediction_target_definitions()
    assert gold_frames.strategy_feature_lookbacks()
