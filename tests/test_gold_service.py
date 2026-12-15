"""Tests for the current History Full Gold service contract."""

from __future__ import annotations

import pytest

from application.dataset_contracts import GOLD_DATASET_CONTRACTS, gold_dataset_contract, supported_gold_dataset_ids
from application.services.gold_service import (
    GOLD_RETENTION_KEEP_VERSIONS,
    _dataset_requirements,
    validate_gold_retention_keep_versions,
)


def test_gold_registry_contains_only_history_full_families() -> None:
    expected = {"gold.history.full.m1", "gold.history.extended.m1"}

    assert set(supported_gold_dataset_ids()) == expected
    assert set(GOLD_DATASET_CONTRACTS) == expected


@pytest.mark.parametrize(
    "dataset_id",
    [
        "gold.market.full.m1",
        "gold.market.core.m1",
        "gold.live.full.m1",
        "gold.hybrid.full_l2.m1",
        "gold.history.extended_full.m1",
    ],
)
def test_removed_gold_families_are_rejected(dataset_id: str) -> None:
    with pytest.raises(ValueError, match="Unsupported dataset_id"):
        gold_dataset_contract(dataset_id)


def test_history_full_source_contracts_are_explicit() -> None:
    assert _dataset_requirements("gold.history.full.m1") == [
        ("spot_ohlcv", "1m"),
        ("perps_ohlcv", "1m"),
        ("funding_1m_feature", "1m"),
        ("open_interest_1m_feature", "1m"),
        ("perps_trades_1m_feature", "1m"),
        ("options_trades_1m_feature", "1m"),
    ]
    assert _dataset_requirements("gold.history.extended.m1")[-1] == ("historical_prediction_1m_feature", "1m")


def test_gold_retention_is_fixed_to_three_versions() -> None:
    assert validate_gold_retention_keep_versions(GOLD_RETENTION_KEEP_VERSIONS) == 3
    with pytest.raises(ValueError, match="fixed at 3"):
        validate_gold_retention_keep_versions(2)


@pytest.mark.parametrize("dataset_id", ["gold.history.full.m5", "gold.history.extended.h1"])
def test_non_native_gold_timeframes_are_rejected(dataset_id: str) -> None:
    with pytest.raises(ValueError, match="Unsupported dataset_id"):
        gold_dataset_contract(dataset_id)
