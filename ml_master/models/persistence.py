"""Model kaydetme / yükleme."""
from __future__ import annotations

import joblib

from ..core.exceptions import OperationError
from .preparation import ModelBundle


def save_bundle(bundle: ModelBundle, path: str) -> None:
    try:
        joblib.dump(bundle, path)
    except Exception as exc:
        raise OperationError(f"Model kaydedilemedi: {exc}") from exc


def load_bundle(path: str) -> ModelBundle:
    try:
        bundle = joblib.load(path)
    except Exception as exc:
        raise OperationError(f"Model açılamadı: {exc}") from exc
    if not isinstance(bundle, ModelBundle):
        raise OperationError("Bu dosya ML Master ile kaydedilmiş bir model değil.")
    return bundle
