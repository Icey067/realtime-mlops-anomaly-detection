"""Tests for 70/15/15 splitting, metadata preservation, cooldown, and retrain gating."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from src.config import Settings
from src.mlops.retrain_pipeline import RetrainPipeline
from src.model.eval import load_evaluation_data
from src.model.train import FEATURE_COLUMNS, split_normal_data, train_autoencoder
from src.schemas.telemetry import DriftAlertPayload


def _make_dataset(path, n_normal: int = 200, n_fraud: int = 10) -> None:
    rng = np.random.default_rng(42)
    normal = rng.normal(0.0, 1.0, size=(n_normal, len(FEATURE_COLUMNS)))
    fraud = rng.normal(5.0, 1.0, size=(n_fraud, len(FEATURE_COLUMNS)))
    df_norm = pd.DataFrame(normal, columns=FEATURE_COLUMNS)
    df_norm["Class"] = 0
    df_fraud = pd.DataFrame(fraud, columns=FEATURE_COLUMNS)
    df_fraud["Class"] = 1
    pd.concat([df_norm, df_fraud], ignore_index=True).to_csv(path, index=False)


def test_split_normal_data_70_15_15_and_eval_consistency(tmp_path) -> None:
    dataset_path = tmp_path / "creditcard.csv"
    _make_dataset(dataset_path, n_normal=200, n_fraud=10)

    df = pd.read_csv(dataset_path)
    normal_features = df[df["Class"] == 0][FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    X_train, X_val, X_test = split_normal_data(normal_features, random_state=42)

    assert len(X_train) == 140
    assert len(X_val) == 30
    assert len(X_test) == 30

    eval_normal, eval_fraud, labels, n_normal, n_fraud = load_evaluation_data(dataset_path)
    assert n_normal == 30
    assert n_fraud == 10
    assert np.array_equal(eval_normal, X_test)
    assert len(labels) == 40
    assert len(eval_fraud) == 10


def test_train_autoencoder_preserves_evaluation_block(tmp_path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    dataset_path = tmp_path / "creditcard.csv"
    _make_dataset(dataset_path, n_normal=100, n_fraud=5)

    meta_path = models_dir / "model_metadata.json"
    sentinel_eval = {"roc_auc": 0.9377, "pr_auc": 0.4744}
    meta_path.write_text(json.dumps({"evaluation": sentinel_eval}), encoding="utf-8")

    settings = Settings(
        DATASET_PATH=dataset_path,
        BASELINE_DATA_PATH=tmp_path / "baseline.csv",
        SCALER_PATH=models_dir / "scaler.joblib",
        MODEL_CHECKPOINT_PATH=models_dir / "autoencoder.pt",
        ONNX_MODEL_PATH=models_dir / "autoencoder.onnx",
        ONNX_QUANTIZED_PATH=models_dir / "autoencoder_int8.onnx",
        MLFLOW_TRACKING_URI=f"file://{tmp_path / 'mlruns'}",
    )

    train_autoencoder(settings=settings, epochs=1, batch_size=32)

    updated = json.loads(meta_path.read_text(encoding="utf-8"))
    assert updated["evaluation"] == sentinel_eval
    assert updated["train_samples"] == 70
    assert updated["val_samples"] == 15
    assert updated["test_samples"] == 15
    assert "test_mse_mean" in updated


def test_retrain_cooldown_applies_after_failure(tmp_path) -> None:
    settings = Settings(
        BASELINE_DATA_PATH=tmp_path / "missing_baseline.csv",
        DATASET_PATH=tmp_path / "missing_dataset.csv",
    )
    pipeline = RetrainPipeline(settings=settings, cooldown_seconds=300.0)
    alert = DriftAlertPayload(
        drift_score=0.5,
        threshold=0.15,
        drifted_features=["Amount"],
        alert_level="CRITICAL",
        retrigger_training=True,
    )

    # _execute_retrain_job will fail because baseline/dataset are missing
    succeeded = pipeline._execute_retrain_job(alert)
    assert succeeded is False
    assert pipeline._last_retrain_time > 0.0

    # Subsequent trigger within cooldown must be ignored
    assert pipeline.handle_drift_alert(alert) is False


def test_replacement_gate_rejects_worse_model_and_accepts_better() -> None:
    from sklearn.preprocessing import StandardScaler

    pipeline = RetrainPipeline()
    old_val = np.zeros((10, 30), dtype=np.float32)
    recent_val = np.ones((10, 30), dtype=np.float32)

    scaler = StandardScaler().fit(np.vstack([old_val, recent_val]))
    old_pred = MagicMock(is_ready=True, scaler=scaler)
    # Reconstruction with error 0.5 in scaled space -> recon_raw = raw + 0.5 * scale
    old_pred.reconstruct_features.side_effect = lambda x: x + 0.5 * scaler.scale_

    worse_old_pred = MagicMock(is_ready=True, scaler=scaler)
    worse_old_pred.reconstruct_features.side_effect = [
        old_val + 0.6 * scaler.scale_,  # worse on old_val
        recent_val + 0.2 * scaler.scale_,
    ]
    assert pipeline._passes_replacement_gate(old_pred, worse_old_pred, old_val, recent_val) is False

    worse_recent_pred = MagicMock(is_ready=True, scaler=scaler)
    worse_recent_pred.reconstruct_features.side_effect = [
        old_val + 0.4 * scaler.scale_,  # better on old_val
        recent_val + 0.7 * scaler.scale_,  # worse on recent_val
    ]
    assert pipeline._passes_replacement_gate(old_pred, worse_recent_pred, old_val, recent_val) is False

    better_pred = MagicMock(is_ready=True, scaler=scaler)
    better_pred.reconstruct_features.side_effect = [
        old_val + 0.4 * scaler.scale_,
        recent_val + 0.4 * scaler.scale_,
    ]
    assert pipeline._passes_replacement_gate(old_pred, better_pred, old_val, recent_val) is True


def test_retrain_job_clears_stale_evaluation_when_model_replaced(tmp_path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    baseline_path = tmp_path / "baseline.csv"
    _make_dataset(baseline_path, n_normal=60, n_fraud=0)

    live_meta = models_dir / "model_metadata.json"
    live_meta.write_text(
        json.dumps({"evaluation": {"roc_auc": 0.94}, "marker": "original"}),
        encoding="utf-8",
    )

    settings = Settings(
        BASELINE_DATA_PATH=baseline_path,
        DATASET_PATH=tmp_path / "creditcard.csv",
        SCALER_PATH=models_dir / "scaler.joblib",
        MODEL_CHECKPOINT_PATH=models_dir / "autoencoder.pt",
        ONNX_MODEL_PATH=models_dir / "autoencoder.onnx",
        ONNX_QUANTIZED_PATH=models_dir / "autoencoder_int8.onnx",
        MLFLOW_TRACKING_URI=f"file://{tmp_path / 'mlruns'}",
    )
    pipeline = RetrainPipeline(settings=settings)
    alert = DriftAlertPayload(
        drift_score=0.4,
        threshold=0.15,
        drifted_features=["V1"],
        alert_level="CRITICAL",
        retrigger_training=True,
    )
    recent_samples = np.zeros((30, len(FEATURE_COLUMNS)), dtype=np.float32).tolist()

    with (
        patch("src.model.quantize.benchmark_sessions", return_value=(0.1, 0.1)),
        patch.object(pipeline, "_passes_replacement_gate", return_value=True),
    ):
        accepted = pipeline._execute_retrain_job(alert, recent_samples=recent_samples)

    assert accepted is True
    updated_meta = json.loads(live_meta.read_text(encoding="utf-8"))
    assert "evaluation" not in updated_meta
    assert settings.MODEL_CHECKPOINT_PATH.exists()


def test_retrain_job_keeps_old_model_when_gate_rejects(tmp_path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    baseline_path = tmp_path / "baseline.csv"
    _make_dataset(baseline_path, n_normal=60, n_fraud=0)

    live_meta = models_dir / "model_metadata.json"
    live_meta.write_text(json.dumps({"marker": "original"}), encoding="utf-8")

    settings = Settings(
        BASELINE_DATA_PATH=baseline_path,
        DATASET_PATH=tmp_path / "creditcard.csv",
        SCALER_PATH=models_dir / "scaler.joblib",
        MODEL_CHECKPOINT_PATH=models_dir / "autoencoder.pt",
        ONNX_MODEL_PATH=models_dir / "autoencoder.onnx",
        ONNX_QUANTIZED_PATH=models_dir / "autoencoder_int8.onnx",
        MLFLOW_TRACKING_URI=f"file://{tmp_path / 'mlruns'}",
    )
    pipeline = RetrainPipeline(settings=settings)
    alert = DriftAlertPayload(
        drift_score=0.4,
        threshold=0.15,
        drifted_features=["V1"],
        alert_level="CRITICAL",
        retrigger_training=True,
    )

    recent_samples = np.zeros((30, len(FEATURE_COLUMNS)), dtype=np.float32).tolist()

    with (
        patch("src.model.quantize.benchmark_sessions", return_value=(0.1, 0.1)),
        patch.object(pipeline, "_passes_replacement_gate", return_value=False),
    ):
        accepted = pipeline._execute_retrain_job(alert, recent_samples=recent_samples)

    assert accepted is False
    assert json.loads(live_meta.read_text(encoding="utf-8")) == {"marker": "original"}
    assert not settings.MODEL_CHECKPOINT_PATH.exists()
