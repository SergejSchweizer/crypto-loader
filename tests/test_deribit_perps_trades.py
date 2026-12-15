"""Tests for Deribit trade adapter pagination safeguards."""

from __future__ import annotations

from typing import Any, cast

import pytest

from ingestion.exchanges import deribit_perps_trades
from ingestion.http_client import HttpClientError


def test_fetch_perps_trades_range_defaults_to_500_row_pages(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    counts: list[int] = []

    def _fake_get_json(url: str, params: dict[str, object]) -> dict[str, object]:
        del url
        counts.append(int(cast(Any, params["count"])))
        return {
            "result": {
                "trades": [{"timestamp": int(cast(Any, params["start_timestamp"])), "trade_id": "id-1"}],
                "has_more": False,
            }
        }

    monkeypatch.setattr(deribit_perps_trades, "get_json", _fake_get_json)
    rows = deribit_perps_trades.fetch_perps_trades_range(
        symbol="BTC-PERPETUAL",
        market="perp",
        start_open_ms=1_700_000_000_000,
        end_open_ms=1_700_000_100_000,
    )

    assert len(rows) == 1
    assert counts == [500]


def test_fetch_perps_trades_range_page_size_env_override(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    counts: list[int] = []

    def _fake_get_json(url: str, params: dict[str, object]) -> dict[str, object]:
        del url
        counts.append(int(cast(Any, params["count"])))
        return {
            "result": {
                "trades": [{"timestamp": int(cast(Any, params["start_timestamp"])), "trade_id": "id-1"}],
                "has_more": False,
            }
        }

    monkeypatch.setenv("DEPTH_DERIBIT_PERP_TRADES_PAGE_SIZE", "7")
    monkeypatch.setattr(deribit_perps_trades, "get_json", _fake_get_json)
    rows = deribit_perps_trades.fetch_perps_trades_range(
        symbol="BTC-PERPETUAL",
        market="perp",
        start_open_ms=1_700_000_000_000,
        end_open_ms=1_700_000_100_000,
    )

    assert len(rows) == 1
    assert counts == [7]


def test_fetch_perps_trades_range_stops_when_has_more_false(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    calls: list[int] = []

    def _fake_get_json(url: str, params: dict[str, object]) -> dict[str, object]:
        del url
        calls.append(int(cast(Any, params["start_timestamp"])))
        return {
            "result": {
                "trades": [
                    {"timestamp": int(cast(Any, params["start_timestamp"])), "trade_id": f"id-{len(calls)}"},
                ],
                "has_more": False,
            }
        }

    monkeypatch.setattr(deribit_perps_trades, "get_json", _fake_get_json)
    rows = deribit_perps_trades.fetch_perps_trades_range(
        symbol="BTC-PERPETUAL",
        market="perp",
        start_open_ms=1_700_000_000_000,
        end_open_ms=1_700_000_100_000,
        count=1,
    )
    assert len(rows) == 1
    assert len(calls) == 1


def test_fetch_perps_trades_range_respects_max_pages_env(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    calls: list[int] = []

    def _fake_get_json(url: str, params: dict[str, object]) -> dict[str, object]:
        del url
        cursor = int(cast(Any, params["start_timestamp"]))
        calls.append(cursor)
        return {
            "result": {
                "trades": [{"timestamp": cursor, "trade_id": f"id-{len(calls)}"}],
                "has_more": True,
            }
        }

    monkeypatch.setenv("DEPTH_DERIBIT_PERP_TRADES_MAX_PAGES_PER_RANGE", "3")
    monkeypatch.setattr(deribit_perps_trades, "get_json", _fake_get_json)
    rows = deribit_perps_trades.fetch_perps_trades_range(
        symbol="BTC-PERPETUAL",
        market="perp",
        start_open_ms=1_700_000_000_000,
        end_open_ms=1_700_000_100_000,
        count=1,
    )
    assert len(calls) == 3
    assert len(rows) == 3


def test_fetch_perps_trades_range_paginates_from_max_page_timestamp(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    calls: list[int] = []

    def _fake_get_json(url: str, params: dict[str, object]) -> dict[str, object]:
        del url
        cursor = int(cast(Any, params["start_timestamp"]))
        calls.append(cursor)
        if len(calls) == 1:
            return {
                "result": {
                    "trades": [
                        {"timestamp": cursor + 1, "trade_id": "later"},
                        {"timestamp": cursor, "trade_id": "earlier"},
                    ],
                    "has_more": True,
                }
            }
        return {
            "result": {
                "trades": [{"timestamp": cursor, "trade_id": "next"}],
                "has_more": False,
            }
        }

    monkeypatch.setattr(deribit_perps_trades, "get_json", _fake_get_json)
    rows = deribit_perps_trades.fetch_perps_trades_range(
        symbol="BTC-PERPETUAL",
        market="perp",
        start_open_ms=100,
        end_open_ms=105,
        count=2,
    )

    assert calls == [100, 102]
    assert rows == [
        {"timestamp": 100, "trade_id": "earlier"},
        {"timestamp": 101, "trade_id": "later"},
        {"timestamp": 102, "trade_id": "next"},
    ]


def test_perps_trades_base_url_env_override(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("DEPTH_DERIBIT_PERP_TRADES_BASE_URL", "https://example.org///")
    assert deribit_perps_trades._perps_trades_base_url() == "https://example.org"


def test_fetch_perps_trades_range_falls_back_on_route_failure(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    calls: list[str] = []

    def _fake_get_json(url: str, params: dict[str, object]) -> dict[str, object]:
        calls.append(url)
        if "history.deribit.com" in url:
            raise HttpClientError("Connection error for x: [Errno 113] No route to host")
        return {
            "result": {
                "trades": [
                    {
                        "timestamp": int(cast(Any, params["start_timestamp"])),
                        "trade_id": "id-1",
                    }
                ],
                "has_more": False,
            }
        }

    monkeypatch.setattr(deribit_perps_trades, "get_json", _fake_get_json)
    rows = deribit_perps_trades.fetch_perps_trades_range(
        symbol="BTC-PERPETUAL",
        market="perp",
        start_open_ms=1_700_000_000_000,
        end_open_ms=1_700_000_100_000,
        count=1,
    )
    assert len(rows) == 1
    assert any("history.deribit.com" in url for url in calls)
    assert any("www.deribit.com" in url for url in calls)


def test_fetch_perps_trades_range_falls_back_on_timeout(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    calls: list[str] = []

    def _fake_get_json(url: str, params: dict[str, object]) -> dict[str, object]:
        calls.append(url)
        if "history.deribit.com" in url:
            raise HttpClientError("Connection error for x: timed out")
        return {
            "result": {
                "trades": [
                    {
                        "timestamp": int(cast(Any, params["start_timestamp"])),
                        "trade_id": "id-1",
                    }
                ],
                "has_more": False,
            }
        }

    monkeypatch.setenv("DEPTH_DERIBIT_PERP_TRADES_ROUTE_RETRY_ATTEMPTS", "1")
    monkeypatch.setattr(deribit_perps_trades, "get_json", _fake_get_json)
    rows = deribit_perps_trades.fetch_perps_trades_range(
        symbol="BTC-PERPETUAL",
        market="perp",
        start_open_ms=1_700_000_000_000,
        end_open_ms=1_700_000_100_000,
    )
    assert len(rows) == 1
    assert any("history.deribit.com" in url for url in calls)
    assert any("www.deribit.com" in url for url in calls)


def test_fetch_perps_trades_range_retries_route_failure_before_success(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    calls = {"n": 0}

    def _fake_get_json(url: str, params: dict[str, object]) -> dict[str, object]:
        del url
        calls["n"] += 1
        if calls["n"] < 3:
            raise HttpClientError("Connection error for x: [Errno 113] No route to host")
        return {
            "result": {
                "trades": [{"timestamp": int(cast(Any, params["start_timestamp"])), "trade_id": "id-1"}],
                "has_more": False,
            }
        }

    monkeypatch.setenv("DEPTH_DERIBIT_PERP_TRADES_ROUTE_RETRY_ATTEMPTS", "3")
    monkeypatch.setenv("DEPTH_DERIBIT_PERP_TRADES_ROUTE_RETRY_BACKOFF_BASE_S", "0")
    monkeypatch.setattr(deribit_perps_trades, "get_json", _fake_get_json)
    rows = deribit_perps_trades.fetch_perps_trades_range(
        symbol="BTC-PERPETUAL",
        market="perp",
        start_open_ms=1_700_000_000_000,
        end_open_ms=1_700_000_100_000,
        count=1,
    )
    assert len(rows) == 1
    assert calls["n"] == 3


def test_fetch_perps_trades_range_falls_back_to_currency_endpoint_and_filters_instrument(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    calls: list[str] = []

    def _fake_get_json(url: str, params: dict[str, object]) -> dict[str, object]:
        calls.append(url)
        if "get_last_trades_by_instrument_and_time" in url:
            raise HttpClientError("Connection error for x: [Errno 113] No route to host")
        assert params["kind"] == "future"
        return {
            "result": {
                "trades": [
                    {
                        "timestamp": 100,
                        "trade_id": "a",
                        "instrument_name": "BTC-PERPETUAL",
                    },
                    {
                        "timestamp": 101,
                        "trade_id": "b",
                        "instrument_name": "BTC-30JUN26",
                    },
                ],
                "has_more": False,
            }
        }

    monkeypatch.setattr(deribit_perps_trades, "get_json", _fake_get_json)
    rows = deribit_perps_trades.fetch_perps_trades_range(
        symbol="BTC-PERPETUAL",
        market="perp",
        start_open_ms=100,
        end_open_ms=101,
        count=10,
    )
    assert any("get_last_trades_by_instrument_and_time" in url for url in calls)
    assert any("get_last_trades_by_currency_and_time" in url for url in calls)
    assert rows == [{"timestamp": 100, "trade_id": "a", "instrument_name": "BTC-PERPETUAL"}]


def test_extract_rows_and_has_more_helpers() -> None:
    payload = {"result": {"trades": [{"timestamp": 1, "trade_id": "a"}, "x"], "has_more": True}}
    assert deribit_perps_trades._extract_result_rows(payload) == [{"timestamp": 1, "trade_id": "a"}]
    assert deribit_perps_trades._has_more(payload) is True
    assert deribit_perps_trades._has_more({"result": {}}) is False
    assert deribit_perps_trades._extract_result_rows({"result": {"trades": "bad"}}) == []
    with pytest.raises(ValueError, match="Unexpected Deribit perps_trades response payload"):
        deribit_perps_trades._extract_result_rows({})


def test_fetch_perps_trades_range_validates_inputs() -> None:
    assert (
        deribit_perps_trades.fetch_perps_trades_range(
            symbol="BTC-PERPETUAL",
            market="perp",
            start_open_ms=2,
            end_open_ms=1,
        )
        == []
    )
    with pytest.raises(ValueError, match="count must be positive"):
        deribit_perps_trades.fetch_perps_trades_range(
            symbol="BTC-PERPETUAL",
            market="perp",
            start_open_ms=1,
            end_open_ms=2,
            count=0,
        )


def test_fetch_perps_trades_range_rejects_non_dict_payload(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(deribit_perps_trades, "get_json", lambda *args, **kwargs: [])  # type: ignore[return-value]
    with pytest.raises(ValueError, match="Unexpected Deribit perps_trades response format"):
        deribit_perps_trades.fetch_perps_trades_range(
            symbol="BTC-PERPETUAL",
            market="perp",
            start_open_ms=1,
            end_open_ms=2,
            count=1,
        )


def test_fetch_perps_trades_range_deduplicates_and_filters_range(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    def _fake_get_json(url: str, params: dict[str, object]) -> dict[str, object]:
        del url, params
        return {
            "result": {
                "trades": [
                    {"timestamp": 100, "trade_id": "a"},
                    {"timestamp": 100, "trade_id": "a"},
                    {"timestamp": 101, "trade_id": "b"},
                    {"timestamp": 9999, "trade_id": "out"},
                ],
                "has_more": False,
            }
        }

    monkeypatch.setattr(deribit_perps_trades, "get_json", _fake_get_json)
    rows = deribit_perps_trades.fetch_perps_trades_range(
        symbol="BTC-PERPETUAL",
        market="perp",
        start_open_ms=100,
        end_open_ms=101,
        count=10,
    )
    assert rows == [{"timestamp": 100, "trade_id": "a"}, {"timestamp": 101, "trade_id": "b"}]


def test_fetch_perps_trades_all_with_on_page_and_dedup(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(deribit_perps_trades, "_utc_now_ms", lambda: 2_000)
    calls = {"n": 0}

    def _fake_range(**kwargs: object) -> list[dict[str, object]]:
        calls["n"] += 1
        if calls["n"] == 1:
            return [{"timestamp": 1_500, "trade_id": "x"}, {"timestamp": 1_600, "trade_id": "y"}]
        if calls["n"] == 2:
            return [{"timestamp": 1_500, "trade_id": "x"}]
        return []

    pages: list[list[dict[str, object]]] = []
    monkeypatch.setattr(deribit_perps_trades, "fetch_perps_trades_range", _fake_range)
    rows = deribit_perps_trades.fetch_perps_trades_all(symbol="BTC-PERPETUAL", market="perp", on_page=pages.append)
    assert pages
    assert rows == [{"timestamp": 1_500, "trade_id": "x"}, {"timestamp": 1_600, "trade_id": "y"}]
