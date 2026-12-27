"""Retraining orchestration triggered by drift alerts."""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import Settings, get_settings
from src.model.predictor import AnomalyPredictor, get_predictor
from src.model.quantize import run_export_and_quantization
from src.model.train import FEATURE_COLUMNS, split_normal_data, train_autoencoder
from src.schemas.telemetry import DriftAlertPayload

logger = logging.getLogger(__name__)


class RetrainPipeline:
    """Runs retraining in a background thread with a cooldown and single-flight guard."""

    def __init__(self, settings: Settings | None = None, cooldown_seconds: float = 300.0) -> None:
        self.settings = settings or get_settings()
        self.cooldown_seconds = cooldown_seconds
        self._last_retrain_time: float = 0.0
        self._lock = threading.Lock()
        self._is_retraining = False

    def handle_drift_alert(
        self,
        alert: DriftAlertPayload,
        recent_samples: list[list[float]] | None = None,
    ) -> bool:
        """Start a retrain job if none is running and the cooldown has elapsed."""
        now = time.time()
        with self._lock:
            if self._is_retraining:
                logger.warning("Ignoring retrain trigger: a retrain is already running")
                return False

            elapsed = now - self._last_retrain_time
            if elapsed < self.cooldown_seconds:
                logger.info(
                    "Ignoring retrain trigger: %.1fs of cooldown remaining",
                    self.cooldown_seconds - elapsed,
                )
                return False

            self._is_retraining = True

        thread = threading.Thread(
            target=self._execute_retrain_job,
            args=(alert, recent_samples),
            name="sentinel-retrain-worker",
            daemon=True,
        )
        thread.start()
        return True

    def _load_baseline_features(self) -> np.ndarray:
        """Load normal baseline features from baseline_distribution.csv or DATASET_PATH."""
        if self.settings.BASELINE_DATA_PATH.exists():
            df = pd.read_csv(self.settings.BASELINE_DATA_PATH)
            return df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)

        if self.settings.DATASET_PATH.exists():
            df = pd.read_csv(self.settings.DATASET_PATH)
            if "Class" in df.columns:
                df = df[df["Class"] == 0]
            return df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)

        raise FileNotFoundError("No baseline or dataset available for drift retraining")

    def _passes_replacement_gate(
        self,
        old_predictor: AnomalyPredictor,
        candidate_predictor: AnomalyPredictor,
        old_val: np.ndarray,
        recent_val: np.ndarray | None,
    ) -> bool:
        """Accept candidate only if it does no worse on held-out old and recent validation data."""
        if not candidate_predictor.is_ready:
            logger.error("Candidate predictor failed to load; rejecting replacement")
            return False

        if not old_predictor.is_ready or old_predictor.scaler is None:
            return True

        ref_scaler = old_predictor.scaler

        def _fair_mse(predictor: AnomalyPredictor, raw_features: np.ndarray) -> float:
            recon_raw = predictor.reconstruct_features(raw_features)
            diff = ref_scaler.transform(raw_features) - ref_scaler.transform(recon_raw)
            return float(np.mean(diff**2))

        old_mse_on_old = _fair_mse(old_predictor, old_val)
        new_mse_on_old = _fair_mse(candidate_predictor, old_val)
        if new_mse_on_old > old_mse_on_old:
            logger.warning(
                "Rejecting retrained model: validation old MSE worsened (%.6f -> %.6f)",
                old_mse_on_old,
                new_mse_on_old,
            )
            return False

        if recent_val is not None and len(recent_val) > 0:
            old_mse_on_recent = _fair_mse(old_predictor, recent_val)
            new_mse_on_recent = _fair_mse(candidate_predictor, recent_val)
            if new_mse_on_recent > old_mse_on_recent:
                logger.warning(
                    "Rejecting retrained model: validation recent MSE worsened (%.6f -> %.6f)",
                    old_mse_on_recent,
                    new_mse_on_recent,
                )
                return False

        return True

    def _execute_retrain_job(
        self,
        alert: DriftAlertPayload,
        recent_samples: list[list[float]] | None = None,
    ) -> bool:
        logger.info(
            "Starting retrain for drift score %.3f; drifted features: %s",
            alert.drift_score,
            alert.drifted_features,
        )
        start_time = time.perf_counter()

        try:
            old_features = self._load_baseline_features()
            old_train, old_val, old_test = split_normal_data(old_features, random_state=42)

            recent_val: np.ndarray | None = None
            if recent_samples and len(recent_samples) >= 3:
                recent_arr = np.asarray(recent_samples, dtype=np.float32)
                rec_train, recent_val, rec_test = split_normal_data(recent_arr, random_state=42)
                X_train = np.vstack([old_train, rec_train])
                X_val = np.vstack([old_val, recent_val])
                X_test = np.vstack([old_test, rec_test])
            else:
                X_train, X_val, X_test = old_train, old_val, old_test

            with tempfile.TemporaryDirectory(prefix="sentinel_retrain_") as tmp_dir:
                stage_dir = Path(tmp_dir)
                staged_settings = self.settings.model_copy(
                    update={
                        "SCALER_PATH": stage_dir / "scaler.joblib",
                        "MODEL_CHECKPOINT_PATH": stage_dir / "autoencoder.pt",
                        "ONNX_MODEL_PATH": stage_dir / "autoencoder.onnx",
                        "ONNX_QUANTIZED_PATH": stage_dir / "autoencoder_int8.onnx",
                    }
                )

                live_meta = self.settings.MODEL_CHECKPOINT_PATH.parent / "model_metadata.json"
                if live_meta.exists():
                    shutil.copy2(live_meta, stage_dir / "model_metadata.json")

                logger.info("Step 1/3: retraining on %d train samples", len(X_train))
                train_autoencoder(
                    settings=staged_settings,
                    epochs=10,
                    train_val_test_raw=(X_train, X_val, X_test),
                )

                logger.info("Step 2/3: exporting and quantizing")
                run_export_and_quantization(settings=staged_settings)

                old_predictor = AnomalyPredictor(self.settings)
                cand_predictor = AnomalyPredictor(staged_settings)
                if not self._passes_replacement_gate(old_predictor, cand_predictor, old_val, recent_val):
                    return False

                staged_meta = stage_dir / "model_metadata.json"
                if staged_meta.exists():
                    with open(staged_meta, encoding="utf-8") as f:
                        meta = json.load(f)
                    meta.pop("evaluation", None)
                    with open(staged_meta, "w", encoding="utf-8") as f:
                        json.dump(meta, f, indent=2)

                live_models_dir = self.settings.MODEL_CHECKPOINT_PATH.parent
                live_models_dir.mkdir(parents=True, exist_ok=True)
                for src_path in stage_dir.iterdir():
                    if src_path.is_file():
                        shutil.copy2(src_path, live_models_dir / src_path.name)

            train_df = pd.DataFrame(X_train, columns=FEATURE_COLUMNS)
            baseline_sample = train_df.sample(n=min(len(train_df), 25000), random_state=42)
            self.settings.BASELINE_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
            baseline_sample.to_csv(self.settings.BASELINE_DATA_PATH, index=False)

            logger.info("Step 3/3: reloading predictor")
            get_predictor().hot_reload()

            logger.info("Retrain finished in %.2f seconds", time.perf_counter() - start_time)
            return True
        except Exception:
            logger.exception("Retrain failed")
            return False
        finally:
            with self._lock:
                self._last_retrain_time = time.time()
                self._is_retraining = False


retrain_pipeline = RetrainPipeline()
