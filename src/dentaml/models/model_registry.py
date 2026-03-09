"""Model persistence: save/load with metadata."""

import json
from datetime import datetime
from pathlib import Path

import joblib

from dentaml.config.settings import settings


def save_model(model: object, name: str, metrics: dict | None = None) -> Path:
    """Save a trained model with metadata."""
    model_dir = settings.models_path
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / f"{name}.joblib"
    meta_path = model_dir / f"{name}_meta.json"

    joblib.dump(model, model_path)

    metadata = {
        "name": name,
        "saved_at": datetime.now().isoformat(),
        "model_type": type(model).__name__,
        "metrics": metrics or {},
    }
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return model_path


def load_model(name: str) -> object:
    """Load a previously saved model."""
    model_path = settings.models_path / f"{name}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    return joblib.load(model_path)


def load_metadata(name: str) -> dict:
    """Load model metadata."""
    meta_path = settings.models_path / f"{name}_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata not found: {meta_path}")
    with open(meta_path) as f:
        return json.load(f)
