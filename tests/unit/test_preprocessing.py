"""Unit tests verifying leak-free preprocessing and train-only SMOTE guarantees."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_processing.imbalance_experiments import (
    apply_smote_train_only,
    compute_class_weight_config,
)
from src.data_processing.preprocessing import (
    ORDERED_FEATURE_COLUMNS,
    load_preprocessor,
    log1p_amount,
    prepare_splits,
    save_preprocessing_artifacts,
)


def _make_synthetic_creditcard_df(n_legit: int = 400, n_fraud: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    n_total = n_legit + n_fraud
    data: dict[str, np.ndarray] = {
        "Time": rng.uniform(0, 172_800, size=n_total),
        "Amount": rng.exponential(scale=80.0, size=n_total),
    }
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(loc=0.0, scale=1.0, size=n_total)
    y = np.array([0] * n_legit + [1] * n_fraud, dtype=int)
    # Shift fraud slightly on one anonymized component
    data["V14"][y == 1] -= 3.0
    data["Class"] = y
    df = pd.DataFrame(data)
    # Inject 2 exact duplicates (1 legit, 1 fraud) to test deduplication before split
    return pd.concat([df, df.iloc[[0, n_legit]]], ignore_index=True)


class TestPreprocessingPipeline(unittest.TestCase):
    def test_log1p_amount_rejects_negative(self) -> None:
        with self.assertRaises(ValueError):
            log1p_amount(np.array([10.0, -0.5, 5.0]))
        result = log1p_amount(np.array([0.0, 99.0]))
        np.testing.assert_allclose(result, np.log1p([0.0, 99.0]))

    def test_prepare_splits_prevents_leakage_and_stratifies(self) -> None:
        df = _make_synthetic_creditcard_df()
        splits = prepare_splits(df, drop_duplicates=True, val_size=0.15, test_size=0.15, random_state=42)

        # Duplicates removed before split
        self.assertEqual(splits.split_metadata["deduplication"]["rows_removed"], 2)
        self.assertTrue(splits.leakage_checks["all_passed"])
        self.assertEqual(splits.leakage_checks["exact_row_overlap_train_val"], 0)
        self.assertEqual(splits.leakage_checks["exact_row_overlap_train_test"], 0)
        self.assertEqual(splits.leakage_checks["exact_row_overlap_val_test"], 0)
        self.assertTrue(splits.leakage_checks["time_scaler_fitted_on_train_only"])
        self.assertTrue(splits.leakage_checks["amount_scaler_fitted_on_train_only"])

        # Feature count matches ordered input columns (30 features, Class excluded)
        self.assertEqual(splits.X_train.shape[1], len(ORDERED_FEATURE_COLUMNS))
        self.assertEqual(splits.X_val.shape[1], len(ORDERED_FEATURE_COLUMNS))
        self.assertEqual(splits.X_test.shape[1], len(ORDERED_FEATURE_COLUMNS))

        # Test distribution retains original fraud ratio
        full_rate = df.drop_duplicates()["Class"].mean()
        self.assertAlmostEqual(float(splits.y_test.mean()), float(full_rate), delta=0.01)

    def test_preprocessor_serialization_roundtrip(self) -> None:
        df = _make_synthetic_creditcard_df()
        splits = prepare_splits(df, drop_duplicates=True, random_state=42)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            paths = save_preprocessing_artifacts(
                splits,
                preprocessor_path=tmp / "preprocessor.joblib",
                metadata_path=tmp / "metadata.json",
                processed_splits_path=tmp / "splits.npz",
            )
            loaded = load_preprocessor(paths["preprocessor"])
            retransformed_test = loaded.transform(splits.X_test_raw)
            np.testing.assert_allclose(retransformed_test, splits.X_test, atol=1e-12)

    def test_smote_and_class_weights_train_only(self) -> None:
        df = _make_synthetic_creditcard_df()
        splits = prepare_splits(df, drop_duplicates=True, random_state=42)
        test_snapshot = splits.X_test.copy()
        y_test_snapshot = splits.y_test.copy()

        cw = compute_class_weight_config(splits.y_train)
        self.assertAlmostEqual(cw["xgboost_scale_pos_weight"], 10.0, delta=0.5)

        X_res, y_res, summary = apply_smote_train_only(
            splits.X_train, splits.y_train, sampling_strategy=0.5, k_neighbors=5, random_state=42
        )
        self.assertGreater(summary["after_fraud"], summary["before_fraud"])
        self.assertEqual(len(X_res), len(y_res))
        # Original test split remains byte-for-byte untouched
        np.testing.assert_array_equal(splits.X_test, test_snapshot)
        np.testing.assert_array_equal(splits.y_test, y_test_snapshot)


if __name__ == "__main__":
    unittest.main()
