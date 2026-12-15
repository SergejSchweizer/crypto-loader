"""Storage orchestration for loader outputs."""

from __future__ import annotations

from collections.abc import Callable

from application.dto import LoaderStorageDTO, PersistOptionsDTO, PersistResultDTO
from ingestion.lake_bronze_writes import (
    save_funding_parquet_lake,
    save_open_interest_parquet_lake,
    save_spot_ohlcv_candles_parquet_lake,
    save_trades_parquet_lake,
    save_volatility_parquet_lake,
)


def persist_loader_outputs_dto(
    storage: LoaderStorageDTO,
    options: PersistOptionsDTO,
    save_spot_ohlcv_lake_fn: Callable[..., list[str]] = save_spot_ohlcv_candles_parquet_lake,
    save_open_interest_lake_fn: Callable[..., list[str]] = save_open_interest_parquet_lake,
    save_funding_lake_fn: Callable[..., list[str]] = save_funding_parquet_lake,
    save_trades_lake_fn: Callable[..., list[str]] = save_trades_parquet_lake,
    save_volatility_lake_fn: Callable[..., list[str]] = save_volatility_parquet_lake,
) -> PersistResultDTO:
    """Persist fetched datasets to parquet lake."""

    result = PersistResultDTO()
    if options.save_parquet_lake:
        for market_key, candles_by_exchange in storage.candles.items():
            result.parquet_files.extend(
                save_spot_ohlcv_lake_fn(
                    candles_by_exchange=candles_by_exchange,
                    market=market_key,
                    lake_root=options.lake_root,
                )
            )
        if options.open_interest_requested:
            for market_key, open_interest_by_exchange in storage.open_interest.items():
                result.parquet_files.extend(
                    save_open_interest_lake_fn(
                        open_interest_by_exchange=open_interest_by_exchange,
                        market=market_key,
                        lake_root=options.lake_root,
                    )
                )
        if options.funding_requested:
            for market_key, funding_by_exchange in storage.funding.items():
                result.parquet_files.extend(
                    save_funding_lake_fn(
                        funding_by_exchange=funding_by_exchange,
                        market=market_key,
                        lake_root=options.lake_root,
                    )
                )
        if options.volatility_index_data_requested:
            for market_key, volatility_by_exchange in storage.volatility_index_data.items():
                result.parquet_files.extend(
                    save_volatility_lake_fn(
                        volatility_by_exchange=volatility_by_exchange,
                        market=market_key,
                        dataset_type="volatility_index_data",
                        lake_root=options.lake_root,
                    )
                )
        if options.trades_requested:
            for trade_market_key, trades_by_exchange in storage.trades.items():
                result.parquet_files.extend(
                    save_trades_lake_fn(
                        trades_by_exchange=trades_by_exchange,
                        market=trade_market_key,
                        lake_root=options.lake_root,
                    )
                )

    return result
