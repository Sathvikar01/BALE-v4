"""Load real datasets from downloaded CSV files."""

import os
import re
import numpy as np
import pandas as pd
from typing import Any, Dict, Optional, Tuple

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")


def load_dataset(cfg: dict) -> dict:
    """Load a dataset from a local CSV file specified in config.

    Returns dict with keys: X, y, feature_names, task.
    """
    filename = cfg["file"]
    filepath = os.path.join(DATA_DIR, filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset file not found: {filepath}\n"
            f"Run download_datasets.py first."
        )

    sep = cfg.get("sep", ",")
    decimal = cfg.get("decimal", ".")
    header = cfg.get("header")
    if "header" not in cfg:
        header = 0  # pandas default: first row is header
    elif cfg["header"] is None:
        header = None  # no header row

    df = pd.read_csv(filepath, sep=sep, decimal=decimal, header=header)

    # Handle regex separators (e.g. ",\s*" for adult.data)
    if sep and "\\" in repr(sep):
        # Already handled by pandas sep regex
        pass

    # Drop specified columns
    drop_cols = cfg.get("drop_cols")
    if drop_cols:
        df = df.drop(columns=drop_cols, errors="ignore")

    # Identify target column
    target_col = cfg["target_col"]
    if target_col == -1:
        y = df.iloc[:, -1].values
        X_df = df.iloc[:, :-1]
    elif isinstance(target_col, str):
        y = df[target_col].values
        X_df = df.drop(columns=[target_col])
    elif isinstance(target_col, int):
        y = df.iloc[:, target_col].values
        X_df = df.drop(columns=[df.columns[target_col]])
    else:
        raise ValueError(f"Unsupported target_col type: {type(target_col)}")

    # Get feature names
    feature_names_cfg = cfg.get("feature_names")
    if feature_names_cfg:
        X_df.columns = feature_names_cfg[: len(X_df.columns)]
        feature_names = list(feature_names_cfg)
    else:
        feature_names = [str(c) for c in X_df.columns]

    # Encode categorical columns
    from sklearn.preprocessing import LabelEncoder
    X_vals = X_df.values
    for col_idx in range(X_vals.shape[1]):
        if X_vals[:, col_idx].dtype == object:
            try:
                X_vals[:, col_idx] = LabelEncoder().fit_transform(
                    X_vals[:, col_idx].astype(str)
                )
            except Exception:
                pass
    X = X_vals.astype(float, copy=False)

    # Handle categorical target (classification) -> binary numeric
    task = cfg["task"]
    if task == "classification":
        if y.dtype == object or not np.issubdtype(y.dtype, np.number):
            from sklearn.preprocessing import LabelEncoder
            y = LabelEncoder().fit_transform(y.astype(str))
        y = y.astype(float)

    # Ensure y is numeric
    y = np.asarray(y)
    if y.dtype == object:
        from sklearn.preprocessing import LabelEncoder
        if task == "classification":
            y = LabelEncoder().fit_transform(y.astype(str))
        else:
            y = y.astype(float)

    y = y.astype(float)

    # Drop rows with NaN
    nan_mask = np.isnan(X).any(axis=1) | np.isnan(y)
    if nan_mask.any():
        n_before = len(X)
        X = X[~nan_mask]
        y = y[~nan_mask]
        import warnings
        warnings.warn(f"Dropped {n_before - len(X)}/{n_before} rows with NaN")

    # Handle missing values encoded as -200 (Air Quality dataset)
    neg200_mask = y == -200.0
    if neg200_mask.any():
        X = X[~neg200_mask]
        y = y[~neg200_mask]

    # Subsample if configured
    subsample = cfg.get("subsample")
    random_state = cfg.get("random_state", 42)
    if subsample is not None and subsample < len(X):
        rng = np.random.RandomState(random_state)
        idx = rng.choice(len(X), size=subsample, replace=False)
        X = X[idx]
        y = y[idx]

    return {
        "X": X,
        "y": y,
        "feature_names": feature_names,
        "task": task,
    }
