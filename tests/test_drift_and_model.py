"""
Basic tests for the drift-detection logic and the trained baseline model.

Run with: pytest tests/
"""

from pathlib import Path

import joblib
import pandas as pd
import pytest
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"
MODEL_PATH = ROOT / "models" / "baseline_xgboost.joblib"


@pytest.fixture(scope="module")
def dataset():
    if not DATA_PATH.exists():
        pytest.skip("Telco-Customer-Churn.csv not present (see README Setup).")
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def test_dataset_has_expected_columns(dataset):
    expected = {"customerID", "Churn", "MonthlyCharges", "TotalCharges", "tenure"}
    assert expected.issubset(set(dataset.columns))


def test_ks_test_flags_no_drift_on_identical_distribution(dataset):
    clean = dataset[["MonthlyCharges"]].dropna()
    sample_a = clean.sample(frac=0.5, random_state=1)
    sample_b = clean.sample(frac=0.5, random_state=1)  # same sample, same seed
    result = ks_2samp(sample_a["MonthlyCharges"], sample_b["MonthlyCharges"])
    assert result.pvalue > 0.05


def test_ks_test_flags_drift_after_synthetic_shift(dataset):
    clean = dataset[["MonthlyCharges"]].dropna()
    reference = clean.sample(frac=0.70, random_state=42)
    incoming = clean.drop(reference.index).copy()
    incoming["MonthlyCharges"] *= 1.20  # same 20% shift used in detect_drift.py

    result = ks_2samp(reference["MonthlyCharges"], incoming["MonthlyCharges"])
    assert result.pvalue < 0.05


def test_baseline_model_predicts_valid_probabilities(dataset):
    if not MODEL_PATH.exists():
        pytest.skip("Baseline model not trained yet (run src/train_baseline.py).")
    model = joblib.load(MODEL_PATH)
    X = dataset.drop(columns=["customerID", "Churn"]).sample(5, random_state=0)
    proba = model.predict_proba(X)[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()


# ---- self-healing pipeline -------------------------------------------------
import sys  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
import self_heal  # noqa: E402


def test_detect_drift_flags_shifted_column_only(dataset):
    cfg = self_heal.load_config()
    X, _ = self_heal.prepare(dataset, cfg)
    ref = X.sample(frac=0.7, random_state=42)
    new = X.drop(ref.index).copy()
    new["MonthlyCharges"] *= 1.2
    res = self_heal.detect_drift(ref, new, ["tenure", "MonthlyCharges"], 0.05).set_index("feature")
    assert bool(res.loc["MonthlyCharges", "drift"]) is True
    assert bool(res.loc["tenure", "drift"]) is False


def test_pipeline_is_healthy_when_nothing_changes(dataset):
    if not MODEL_PATH.exists():
        pytest.skip("Baseline model not trained yet.")
    result = self_heal.run(use_llm=False, verbose=False, shift=None, track=False)
    assert result["action"] == "healthy"


def test_dry_run_never_changes_the_champion(dataset):
    if not MODEL_PATH.exists():
        pytest.skip("Baseline model not trained yet.")
    before = MODEL_PATH.stat().st_mtime_ns
    self_heal.run(use_llm=False, verbose=False, shift=["MonthlyCharges=1.2"], dry_run=True, concept="MonthlyCharges", track=False)
    assert MODEL_PATH.stat().st_mtime_ns == before
