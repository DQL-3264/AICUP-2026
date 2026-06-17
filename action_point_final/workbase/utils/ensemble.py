"""Common utilities for model ensembling and evaluation."""
from importlib import import_module
from typing import Any

import numpy as np

try:
    lgb: Any = import_module("lightgbm")
except ImportError:
    lgb = None

try:
    xgb: Any = import_module("xgboost")
except ImportError:
    xgb = None

def pred_proba(model, X):
    """Unified proba interface for scikit-learn, LightGBM, and XGBoost models."""
    lgb_booster = getattr(lgb, "Booster", None) if lgb is not None else None
    xgb_booster = getattr(xgb, "Booster", None) if xgb is not None else None
    if lgb_booster is not None and isinstance(model, lgb_booster):
        return model.predict(X)
    if xgb is not None and xgb_booster is not None and isinstance(model, xgb_booster):
        return model.predict(xgb.DMatrix(X))
    predict_proba = getattr(model, "predict_proba", None)
    if predict_proba is not None:
        return predict_proba(X)
    return model.predict(X)


def positive_class_proba(probs):
    """Return class-1 probabilities from binary model outputs."""
    arr = np.asarray(probs)
    if arr.ndim == 1:
        return arr.astype(float)
    if arr.ndim == 2:
        if arr.shape[1] == 1:
            return arr[:, 0].astype(float)
        return arr[:, 1].astype(float)
    raise ValueError(f"Expected 1D or 2D probability output, got shape {arr.shape}")

def align(probs, src_classes, all_classes):
    """Align prediction probabilities to a unified class label space.
    
    Args:
        probs: (N, num_src_classes) probability array
        src_classes: list of class IDs corresponding to columns of probs
        all_classes: unified list of class IDs
        
    Returns:
        Aligned probability array of shape (N, len(all_classes)).
    """
    out = np.zeros((probs.shape[0], len(all_classes)))
    for i, c in enumerate(src_classes):
        if int(c) in all_classes:
            out[:, all_classes.index(int(c))] = probs[:, i]
    return out

def probability_matrix(probabilities: Any, n_classes: int) -> np.ndarray:
    arr = np.asarray(probabilities, dtype=float)
    if arr.ndim == 1:
        if n_classes != 2:
            raise ValueError(f"1D probabilities are only valid for binary heads, got {n_classes} classes")
        return np.column_stack([1.0 - arr, arr])
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D probabilities, got shape {arr.shape}")
    if arr.shape[1] == n_classes:
        return arr
    if arr.shape[1] == 1 and n_classes == 2:
        positive = arr[:, 0]
        return np.column_stack([1.0 - positive, positive])
    raise ValueError(f"Probability shape {arr.shape} does not match n_classes={n_classes}")
