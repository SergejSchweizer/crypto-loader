"""Tests for funding timeframe normalization behavior."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from ingestion.exchanges import deribit_funding
from ingestion.funding import fetch_funding_all_history, fetch_funding_range, normalize_funding_timeframe
from ingestion.http_client import HttpClientError, HttpClientHttpError


def test_normalize_funding_timeframe_uses_native_deribit_interval() -> None:
    assert normalize_funding_timeframe("deribit", "1m") == "8h"
    assert normalize_funding_timeframe("deribit", "M1") == "8h"
    assert normalize_funding_timeframe("deribit", "8h") == "8h"


def test_normalize_funding_timeframe_rejects_unsupported_values() -> None:
    with pytest.raises(ValueError, match="Unsupported funding timeframe"):
        normalize_funding_timeframe("deribit", "5m")


def test_fetch_funding_all_history_returns_empty_on_http_400(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_fetch_funding_all(
        symbol: str,
        period: str,
        on_page: object | None = None,
        collect: bool = True,
    ) -> list[dict[str, object]]:
        del symbol, period, on_page, collect
        raise HttpClientHttpError("bad request", status_code=400, retryable=False)

    monkeypatch.setattr("ingestion.funding.deribit_funding.fetch_funding_all", fake_fetch_funding_all)

    rows = fetch_funding_all_history(exchange="deribit", symbol="SOL", interval="1m", market="perp")
    assert rows == []


def test_fetch_funding_range_returns_empty_on_http_400(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_fetch_funding_range(
        symbol: str,
        period: str,
        start_open_ms: int,
        end_open_ms: int,
    ) -> list[dict[str, object]]:
        del symbol, period, start_open_ms, end_open_ms
        raise HttpClientHttpError("bad request", status_code=400, retryable=False)

    monkeypatch.setattr("ingestion.funding.deribit_funding.fetch_funding_range", fake_fetch_funding_range)

    rows = fetch_funding_range(
        exchange="deribit",
        symbol="SOL",
        interval="1m",
        start_open_ms=0,
        end_open_ms=60_000,
        market="perp",
    )
    assert rows == []


def test_fetch_funding_range_propagates_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_fetch_funding_range(
        symbol: str,
        period: str,
        start_open_ms: int,
        end_open_ms: int,
    ) -> list[dict[str, object]]:
        del symbol, period, start_open_ms, end_open_ms
        raise HttpClientError("Connection error")

    monkeypatch.setattr("ingestion.funding.deribit_funding.fetch_funding_range", fake_fetch_funding_range)

    with pytest.raises(HttpClientError, match="Connection error"):
        fetch_funding_range(
            exchange="deribit",
            symbol="SOL",
            interval="1m",
            start_open_ms=0,
            end_open_ms=60_000,
            market="perp",
        )


def test_fetch_funding_all_history_propagates_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_fetch_funding_all(**kwargs: object) -> list[dict[str, object]]:
        del kwargs
        raise HttpClientError("Connection error")

    monkeypatch.setattr("ingestion.funding.deribit_funding.fetch_funding_all", fake_fetch_funding_all)

    with pytest.raises(HttpClientError, match="Connection error"):
        fetch_funding_all_history(exchange="deribit", symbol="SOL", interval="1m", market="perp")


@pytest.mark.parametrize(
    ("symbol_input", "expected_symbol"),
    [
        ("BTCUSDT", "BTC-PERPETUAL"),
        ("ETHUSDT", "ETH-PERPETUAL"),
        ("SOLUSDT", "SOL-PERPETUAL"),
    ],
)
def test_fetch_funding_all_history_normalizes_symbol_aliases_for_deribit(
    monkeypatch: pytest.MonkeyPatch,
    symbol_input: str,
    expected_symbol: str,
) -> None:
    captured: dict[str, str] = {}

    def fake_fetch_funding_all(
        symbol: str,
        period: str,
        on_page: object | None = None,
        collect: bool = True,
    ) -> list[dict[str, object]]:
        del on_page, collect
        captured["symbol"] = symbol
        captured["period"] = period
        return [
            {
                "timestamp": 1_700_000_000_000,
                "interest_8h": 0.0001,
                "index_price": 100.0,
                "prev_index_price": 99.0,
            }
        ]

    monkeypatch.setattr("ingestion.funding.deribit_funding.fetch_funding_all", fake_fetch_funding_all)

    rows = fetch_funding_all_history(exchange="deribit", symbol=symbol_input, interval="1m", market="perp")

    assert captured["symbol"] == expected_symbol
    assert captured["period"] == "8h"
    assert len(rows) == 1
    assert rows[0].symbol == expected_symbol
    assert rows[0].interval == "8h"


@pytest.mark.parametrize(
    ("symbol_input", "expected_symbol"),
    [
        ("BTCUSDT", "BTC-PERPETUAL"),
        ("ETHUSDT", "ETH-PERPETUAL"),
        ("SOLUSDT", "SOL-PERPETUAL"),
    ],
)
def test_fetch_funding_range_normalizes_symbol_aliases_for_deribit(
    monkeypatch: pytest.MonkeyPatch,
    symbol_input: str,
    expected_symbol: str,
) -> None:
    captured: dict[str, str] = {}

    def fake_fetch_funding_range(
        symbol: str,
        period: str,
        start_open_ms: int,
        end_open_ms: int,
    ) -> list[dict[str, object]]:
        del start_open_ms, end_open_ms
        captured["symbol"] = symbol
        captured["period"] = period
        return [
            {
                "timestamp": 1_700_000_000_000,
                "interest_8h": 0.0002,
                "index_price": 101.0,
                "prev_index_price": 100.0,
            }
        ]

    monkeypatch.setattr("ingestion.funding.deribit_funding.fetch_funding_range", fake_fetch_funding_range)

    rows = fetch_funding_range(
        exchange="deribit",
        symbol=symbol_input,
        interval="1m",
        start_open_ms=0,
        end_open_ms=60_000,
        market="perp",
    )

    assert captured["symbol"] == expected_symbol
    assert captured["period"] == "8h"
    assert len(rows) == 1
    assert rows[0].symbol == expected_symbol
    assert rows[0].interval == "8h"


def test_parse_funding_row_preserves_raw_timestamp() -> None:
    ts_ms = int(datetime(2026, 4, 28, 12, 8, 34, tzinfo=UTC).timestamp() * 1000)
    parsed = deribit_funding.parse_funding_row(
        symbol="BTC-PERPETUAL",
        period="8h",
        row={"timestamp": ts_ms, "interest_8h": 0.0001, "index_price": 100.0, "prev_index_price": 99.0},
    )
    assert parsed["open_time"] == datetime(2026, 4, 28, 12, 8, 34, tzinfo=UTC)
    assert parsed["close_time"] == datetime(2026, 4, 28, 12, 8, 34, tzinfo=UTC)


def test_parse_funding_row_handles_null_prev_index_price() -> None:
    ts_ms = int(datetime(2026, 4, 28, 12, 8, 34, tzinfo=UTC).timestamp() * 1000)
    parsed = deribit_funding.parse_funding_row(
        symbol="BTC-PERPETUAL",
        period="8h",
        row={"timestamp": ts_ms, "interest_8h": 0.0001, "index_price": 123.45, "prev_index_price": None},
    )
    assert parsed["index_price"] == 123.45
    assert parsed["mark_price"] == 123.45


def test_fetch_funding_all_history_requires_current_collect_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exchange adapter without the current collect argument fails explicitly."""

    calls = 0

    def _old_signature(**kwargs: object) -> list[dict[str, object]]:
        nonlocal calls
        calls += 1
        if "collect" in kwargs:
            raise TypeError("unexpected keyword argument 'collect'")
        return []

    monkeypatch.setattr(deribit_funding, "fetch_funding_all", _old_signature)

    with pytest.raises(TypeError, match="collect"):
        fetch_funding_all_history("deribit", "BTC", "1m", "perp", on_history_chunk=lambda _rows: None)
    assert calls == 1
