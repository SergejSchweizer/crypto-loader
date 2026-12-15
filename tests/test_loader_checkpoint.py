"""Tests for loader checkpoint helper utilities."""

from __future__ import annotations

from application.services.bronze_runtime_service import apply_checkpoint_filter, has_checkpoint_state


def _serialize(parts: tuple[object, ...]) -> str:
    return "|".join(str(item) for item in parts)


def test_apply_checkpoint_filter_drops_completed_tasks() -> None:
    candle_tasks = [("deribit", "spot_ohlcv", "BTC", "1m"), ("deribit", "perp", "ETH", "1m")]
    open_interest_tasks = [("deribit", "BTC", "1m")]
    funding_tasks = [("deribit", "ETH", "1m")]
    volatility_index_data_tasks = [("deribit", "ETH", "1m")]
    trade_tasks = [("deribit", "perp", "BTC"), ("deribit", "option", "ETH")]
    completed = {
        "candle": {_serialize(("deribit", "spot_ohlcv", "BTC", "1m"))},
        "open_interest": set(),
        "funding": {_serialize(("deribit", "ETH", "1m"))},
        "volatility_index_data": {_serialize(("deribit", "BTC", "1m"))},
        "trade": {_serialize(("deribit", "option", "ETH"))},
    }

    pending = apply_checkpoint_filter(
        candle_tasks=candle_tasks,
        open_interest_tasks=open_interest_tasks,
        funding_tasks=funding_tasks,
        volatility_index_data_tasks=volatility_index_data_tasks,
        trade_tasks=trade_tasks,
        completed=completed,
        candle_key_serializer=_serialize,
        open_interest_key_serializer=_serialize,
        funding_key_serializer=_serialize,
        volatility_key_serializer=_serialize,
        trade_key_serializer=_serialize,
    )
    assert pending.candle_tasks == [("deribit", "perp", "ETH", "1m")]
    assert pending.open_interest_tasks == [("deribit", "BTC", "1m")]
    assert pending.funding_tasks == []
    assert pending.volatility_index_data_tasks == [("deribit", "ETH", "1m")]
    assert pending.trade_tasks == [("deribit", "perp", "BTC")]


def test_has_checkpoint_state_detects_any_completed_bucket() -> None:
    empty = {
        "candle": set(),
        "open_interest": set(),
        "funding": set(),
        "volatility_index_data": set(),
        "trade": set(),
    }
    assert not has_checkpoint_state(empty)
    non_empty = {
        "candle": {"x"},
        "open_interest": set(),
        "funding": set(),
        "volatility_index_data": set(),
        "trade": set(),
    }
    assert has_checkpoint_state(non_empty)
