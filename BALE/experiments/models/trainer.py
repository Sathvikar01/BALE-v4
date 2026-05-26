"""Train models on real datasets."""

import numpy as np
from typing import Any, Dict

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, accuracy_score, f1_score

from experiments.models.wrappers import ProbabilityWrapper

_MODEL_REGISTRY = {
    "RandomForestRegressor": RandomForestRegressor,
    "RandomForestClassifier": RandomForestClassifier,
}


def build_model(cfg: dict) -> Any:
    model_type = cfg["type"]
    kwargs = {k: v for k, v in cfg.items() if k != "type"}
    cls = _MODEL_REGISTRY[model_type]
    return cls(**kwargs)


def train_and_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    model_cfg: dict,
    train_size: float = 0.80,
    random_state: int = 42,
) -> Dict[str, Any]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=1.0 - train_size, random_state=random_state,
    )

    model = build_model(model_cfg)
    model.fit(X_train, y_train)

    task = "regression" if isinstance(model, RandomForestRegressor) else "classification"
    metrics = {}

    if task == "regression":
        metrics["train_score"] = model.score(X_train, y_train)
        metrics["test_score"] = r2_score(y_test, model.predict(X_test))
        model_wrapped = model
    else:
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        metrics["train_score"] = accuracy_score(y_train, y_pred_train)
        metrics["test_score"] = accuracy_score(y_test, y_pred_test)
        metrics["train_f1"] = f1_score(y_train, y_pred_train)
        metrics["test_f1"] = f1_score(y_test, y_pred_test)
        model_wrapped = ProbabilityWrapper(model)

    return {
        "model": model_wrapped,
        "X_train": X_train,
        "y_train": y_train,
        "metrics": metrics,
        "task": task,
    }
