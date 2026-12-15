"""Tests for README inventory drift validation."""

from __future__ import annotations

from pathlib import Path

from application.dataset_contracts import supported_gold_dataset_ids
from scripts.validate_gold_catalog import documented_gold_dataset_ids, validate_gold_catalog


def _write_catalog(path: Path, dataset_ids: list[str]) -> None:
    lines = ["# Catalog", "", "## Contract inventory", "", "| Dataset | Purpose |", "| --- | --- |"]
    lines.extend(f"| `{dataset_id}` | Test |" for dataset_id in dataset_ids)
    lines.extend(["", "## Dataset contracts and exact feature membership"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_gold_catalog_validator_accepts_contract_gold_dataset_ids(tmp_path: Path) -> None:
    """The canonical catalog should match the typed Gold contract registry."""

    catalog = tmp_path / "DATASETS.md"
    supported = supported_gold_dataset_ids()
    _write_catalog(catalog, list(supported))

    assert documented_gold_dataset_ids(catalog) == set(supported)
    assert (
        validate_gold_catalog(
            catalog_path=catalog,
            bronze_root=tmp_path / "bronze",
            silver_root=tmp_path / "silver",
            gold_root=tmp_path / "gold",
        )
        == []
    )


def test_gold_catalog_validator_reports_missing_and_unknown_gold_ids(tmp_path: Path) -> None:
    """Catalog drift should fail before stale inventory documentation ships."""

    catalog = tmp_path / "DATASETS.md"
    contracted = sorted(supported_gold_dataset_ids())
    missing = contracted[0]
    _write_catalog(catalog, [*contracted[1:], "gold.unknown.dataset.m1"])

    errors = validate_gold_catalog(
        catalog_path=catalog,
        bronze_root=tmp_path / "bronze",
        silver_root=tmp_path / "silver",
        gold_root=tmp_path / "gold",
    )

    assert any(missing in error for error in errors)
    assert any("gold.unknown.dataset.m1" in error for error in errors)
