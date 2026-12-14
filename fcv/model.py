"""Pembungkus model Random Forest: load, prediksi massal, dan metrik jujur."""
from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import ratings
from .config import METRICS_JSON, MODEL_PKL, MODEL_SHA256


def compute_sha256(path: Path | str) -> str:
    """Hitung digest SHA-256 berkas model secara bertahap."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_sha256(path: Path | str, expected_sha256: str = MODEL_SHA256) -> str:
    """Verifikasi checksum SHA-256 sebelum deserialisasi joblib."""
    actual = compute_sha256(path)
    expected = expected_sha256.strip().lower()
    if actual.lower() != expected:
        raise ValueError(
            f"Integritas model gagal diverifikasi untuk {path}: "
            f"diharapkan {expected}, didapat {actual}."
        )
    return actual


def load_model(path: Path | str = MODEL_PKL, expected_sha256: str | None = MODEL_SHA256):
    """Muat model setelah memverifikasi checksum SHA-256-nya."""
    if expected_sha256 is not None:
        verify_model_sha256(path, expected_sha256)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(path)


def feature_names(model) -> list[str]:
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    raise AttributeError("Model tidak menyimpan nama fitur.")


def attach_predictions(df: pd.DataFrame, model) -> pd.DataFrame:
    """Prediksi seluruh baris sekaligus (26 ribu baris ~0.1 detik).

    Ini yang membuka fitur market scanner: valuasi tidak lagi dihitung
    untuk satu pemain terpilih saja, tapi untuk seluruh dataset.
    """
    features = feature_names(model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred = model.predict(df[features])

    out = df.copy()
    out["pred_eur"] = pred
    out["pred_m"] = out["pred_eur"] / 1_000_000
    out["gap_eur"] = out["pred_eur"] - out["value_eur"]
    out["gap_pct"] = out["gap_eur"] / out["value_eur"] * 100
    out["log_ratio"] = np.log(out["pred_eur"] / out["value_eur"])

    low, high = ratings.verdict_thresholds(out["log_ratio"])
    out["verdict"] = ratings.verdicts(out["log_ratio"], low, high)
    out["residual_z"] = ratings.residual_zscore(out["log_ratio"], out["position_group"])
    out.attrs["verdict_low"] = low
    out.attrs["verdict_high"] = high
    out.attrs["features"] = features
    return out


def importance_table(model) -> pd.DataFrame:
    names = feature_names(model)
    imp = pd.DataFrame({
        "feature": names,
        "importance": model.feature_importances_,
    })
    imp["share"] = imp["importance"] / imp["importance"].sum() * 100
    return imp.sort_values("importance", ascending=False).reset_index(drop=True)


def load_metrics(path=METRICS_JSON) -> dict | None:
    """Metrik holdout hasil scripts/evaluate_model.py (kalau sudah dijalankan)."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        return None
