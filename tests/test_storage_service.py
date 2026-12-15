"""Tests for bronze-build storage orchestration service."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

from application.dto import LoaderStorageDTO, PersistOptionsDTO
from application.services.storage_service import persist_loader_outputs_dto
from ingestion.open_interest import OpenInterestPoint
from ingestion.spot_ohlcv import SpotCandle


def _sample_candle() -> SpotCandle:
    return SpotCandle(
        exchange="deribit",
        symbol="BTCUSDT",
        interval="1m",
        open_time=datetime(2026, 4, 27, 10, 0, tzinfo=UTC),
        close_time=datetime(2026, 4, 27, 10, 0, 59, 999000, tzinfo=UTC),
        open_price=100.0,
        high_price=101.0,
        low_price=99.0,
        close_price=100.5,
        volume=10.0,
        quote_volume=1000.0,
        trade_count=10,
    )


def _sample_open_interest() -> OpenInterestPoint:
    return OpenInterestPoint(
        exchange="deribit",
        symbol="BTCUSDT",
        interval="5m",
        open_time=datetime(2026, 4, 27, 10, 0, tzinfo=UTC),
        close_time=datetime(2026, 4, 27, 10, 4, 59, 999000, tzinfo=UTC),
        open_interest=123.0,
        open_interest_value=456.0,
    )


def test_persist_loader_outputs_dto_dispatches_all_requested_market_families() -> None:
    """The DTO path should dispatch every enabled writer and preserve output order."""

    calls: list[tuple[str, object]] = []

    def writer(name: str, result: str) -> Callable[..., list[str]]:
        def _write(**kwargs: object) -> list[str]:
            calls.append((name, kwargs["market"]))
            return [result]

        return _write

    result = persist_loader_outputs_dto(
        storage=LoaderStorageDTO(
            candles={"spot_ohlcv": {"deribit": {"BTC": [_sample_candle()]}}},
            open_interest={"perp": {"deribit": {"BTC": [_sample_open_interest()]}}},
            funding={"perp": {"deribit": {"BTC": []}}},
            volatility_index_data={"perp": {"deribit": {"BTC": []}}},
            trades={"perp": {"deribit": {"BTC": []}}},
        ),
        options=PersistOptionsDTO(
            save_parquet_lake=True,
            lake_root="lake/bronze",
            open_interest_requested=True,
            funding_requested=True,
            volatility_index_data_requested=True,
            trades_requested=True,
        ),
        save_spot_ohlcv_lake_fn=writer("spot", "spot.parquet"),
        save_open_interest_lake_fn=writer("oi", "oi.parquet"),
        save_funding_lake_fn=writer("funding", "funding.parquet"),
        save_volatility_lake_fn=writer("volatility", "volatility.parquet"),
        save_trades_lake_fn=writer("trades", "trades.parquet"),
    )

    assert result.parquet_files == [
        "spot.parquet",
        "oi.parquet",
        "funding.parquet",
        "volatility.parquet",
        "trades.parquet",
    ]
    assert [name for name, _market in calls] == ["spot", "oi", "funding", "volatility", "trades"]
