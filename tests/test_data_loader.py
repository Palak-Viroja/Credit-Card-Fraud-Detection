"""Tests for dataset loading and validation (src/data_loader.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import TARGET_COLUMN
from src.data_loader import (
    DataQualityError,
    DatasetNotFoundError,
    SchemaValidationError,
    check_duplicates,
    check_dtypes,
    check_infinite_values,
    check_missing_values,
    check_target_distribution,
    load_raw_data,
    remove_duplicates,
    validate_schema,
)


class TestValidateSchema:
    def test_valid_schema_passes(self, synthetic_data):
        validate_schema(synthetic_data, require_target=True)

    def test_missing_feature_column_raises(self, synthetic_data):
        broken = synthetic_data.drop(columns=["V1"])
        with pytest.raises(SchemaValidationError, match="V1"):
            validate_schema(broken)

    def test_missing_target_raises(self, synthetic_data):
        with pytest.raises(SchemaValidationError, match="Class"):
            validate_schema(synthetic_data.drop(columns=[TARGET_COLUMN]))

    def test_non_dataframe_raises(self):
        with pytest.raises(SchemaValidationError):
            validate_schema([[1, 2, 3]])

    def test_features_only_mode(self, synthetic_data):
        # Inference uploads may lack the target: must NOT raise.
        validate_schema(synthetic_data.drop(columns=[TARGET_COLUMN]),
                        require_target=False)


class TestQualityChecks:
    def test_clean_data_passes_checks(self, synthetic_data):
        assert check_missing_values(synthetic_data) == {}
        assert check_infinite_values(synthetic_data) == 0
        assert check_duplicates(synthetic_data) == 0

    def test_missing_values_raise(self, synthetic_data):
        broken = synthetic_data.copy()
        broken.loc[0, "V5"] = np.nan
        with pytest.raises(DataQualityError, match="missing values"):
            check_missing_values(broken)

    def test_infinite_values_raise(self, synthetic_data):
        broken = synthetic_data.copy()
        broken.loc[1, "V3"] = np.inf
        with pytest.raises(DataQualityError, match="infinite"):
            check_infinite_values(broken)

    def test_duplicates_raise(self, synthetic_data):
        duplicated = pd.concat([synthetic_data, synthetic_data.iloc[[0]]],
                               ignore_index=True)
        with pytest.raises(DataQualityError):
            check_duplicates(duplicated)

    def test_invalid_target_values_raise(self, synthetic_data):
        broken = synthetic_data.copy()
        broken.loc[0, TARGET_COLUMN] = 2
        with pytest.raises(DataQualityError, match="only 0 and 1"):
            check_target_distribution(broken)

    def test_non_numeric_column_raises(self, synthetic_data):
        broken = synthetic_data.copy()
        broken["Amount"] = broken["Amount"].astype(str)
        with pytest.raises(DataQualityError, match="Non-numeric"):
            check_dtypes(broken)

    def test_negative_amount_raises(self, synthetic_data):
        from src.data_loader import check_amount_values
        broken = synthetic_data.copy()
        broken.loc[0, "Amount"] = -50.0
        with pytest.raises(DataQualityError, match="negative"):
            check_amount_values(broken)


class TestDistribution:
    def test_class_summary(self, synthetic_data):
        summary = check_target_distribution(synthetic_data)
        assert summary["total"] == 220
        assert summary["fraud"] == 20
        assert summary["legitimate"] == 200
        assert 0 < summary["fraud_rate"] < 1

    def test_remove_duplicates(self, synthetic_data):
        duplicated = pd.concat([synthetic_data, synthetic_data.iloc[[0]]],
                               ignore_index=True)
        cleaned = remove_duplicates(duplicated)
        assert len(cleaned) == len(synthetic_data)
        assert cleaned.duplicated().sum() == 0


class TestLoadRaw:
    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(DatasetNotFoundError, match="not found"):
            load_raw_data(tmp_path / "nope.csv")

    def test_empty_csv_raises(self, tmp_path):
        empty = tmp_path / "empty.csv"
        empty.write_text("")
        with pytest.raises(DataQualityError, match="empty"):
            load_raw_data(empty)