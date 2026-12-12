"""Load only installed, metadata-compatible models and keep their outputs distinct from proxies."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np


MODEL_NAMES = ("vgg16_1d", "resnet18_1d", "densenet_1d")
DISPLAY_NAMES = {"vgg16_1d": "VGG16-1D", "resnet18_1d": "ResNet18-1D", "densenet_1d": "DenseNet-1D"}
MODEL_ROOT = Path(os.environ.get("MINDWAVE_DATA_DIR", str(Path(__file__).parent))).expanduser() / "models"
PREPROCESSING_VERSION = 2


def _artifact_paths(dataset: str, architecture: str) -> tuple[Path, Path]:
    model = MODEL_ROOT / f"{dataset}_{architecture}.keras"
    metadata = MODEL_ROOT / f"{dataset}_{architecture}.json"
    if architecture == "resnet18_1d" and not model.exists():
        legacy_model, legacy_metadata = MODEL_ROOT / f"{dataset}.keras", MODEL_ROOT / f"{dataset}.json"
        if legacy_model.exists():
            return legacy_model, legacy_metadata
    return model, metadata


def _read_metadata(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@lru_cache(maxsize=6)
def _load_cached(path_string: str, modified: int):
    # TensorFlow is optional for signal analysis and only imported when an artifact exists.
    import tensorflow as tf
    return tf.keras.models.load_model(path_string)


def model_inventory(dataset: str) -> list[dict]:
    output = []
    for architecture in MODEL_NAMES:
        model_path, metadata_path = _artifact_paths(dataset, architecture)
        metadata = _read_metadata(metadata_path) if model_path.is_file() and metadata_path.is_file() else None
        channel_names = metadata.get("channel_names") if metadata else None
        usable = bool(
            metadata
            and metadata.get("preprocessing_version") == PREPROCESSING_VERSION
            and isinstance(channel_names, list)
            and len(channel_names) == metadata.get("channels")
        )
        if not model_path.is_file():
            status = "not_installed"
            reason = "No trained weights are installed for this architecture and dataset."
        elif not metadata:
            status = "metadata_missing"
            reason = "Model metadata is missing or unreadable; the weights were not loaded."
        elif not usable:
            status = "incompatible"
            reason = "The model metadata is incomplete or incompatible, including preprocessing or channel order; prediction is disabled."
        else:
            status = "ready"
            reason = None
        output.append({
            "architecture": architecture,
            "name": DISPLAY_NAMES[architecture],
            "status": status,
            "reason": reason,
            "metrics": metadata.get("metrics") if usable else None,
            "sample_rate": metadata.get("sample_rate") if usable else None,
            "channels": metadata.get("channels") if usable else None,
            "channel_names": metadata.get("channel_names") if usable else None,
        })
    return output


def predict_available(dataset: str, data: np.ndarray, sample_rate: int,
                      channels: list[str]) -> list[dict]:
    results = []
    inventory = {item["architecture"]: item for item in model_inventory(dataset)}
    for architecture in MODEL_NAMES:
        item = inventory[architecture]
        result = {key: item[key] for key in ("architecture", "name", "status", "reason", "metrics")}
        if item["status"] != "ready":
            results.append(result)
            continue
        if item["sample_rate"] != sample_rate or item["channels"] != len(channels):
            result.update(status="incompatible_input", reason=(
                f"This model requires {item['channels']} channels at {item['sample_rate']} Hz; "
                f"the recording has {len(channels)} channels at {sample_rate} Hz."
            ))
            results.append(result)
            continue
        expected = [str(name).strip().casefold() for name in item["channel_names"]]
        received = [str(name).strip().casefold() for name in channels]
        if expected != received:
            result.update(status="incompatible_input", reason="The model requires the same EEG channel names in the same order as its training data.")
            results.append(result)
            continue

        model_path, metadata_path = _artifact_paths(dataset, architecture)
        metadata = _read_metadata(metadata_path) or {}
        try:
            model = _load_cached(str(model_path), model_path.stat().st_mtime_ns)
            window_seconds = int(metadata["window_seconds"])
            hop_seconds = int(metadata["hop_seconds"])
            window = window_seconds * sample_rate
            hop = hop_seconds * sample_rate
            segments, starts = [], []
            for start in range(0, len(data) - window + 1, hop):
                segment = data[start:start + window].astype(np.float32)
                segment -= np.mean(segment, axis=0, keepdims=True)
                segment /= np.maximum(np.std(segment, axis=0, keepdims=True), 1e-6)
                segments.append(segment)
                starts.append(start)
            if not segments:
                result.update(status="insufficient_duration", reason=f"At least {window_seconds} seconds are required for this model.")
                results.append(result)
                continue
            probabilities = model.predict(np.asarray(segments, dtype=np.float32), verbose=0).reshape(-1)
            if len(probabilities) != len(starts) or not np.isfinite(probabilities).all():
                raise ValueError("The model returned invalid probability values.")
            class_labels = metadata.get("class_labels", ["negative", "positive"])
            predictions = []
            for index, (start, probability) in enumerate(zip(starts, probabilities), start=1):
                label_index = int(probability >= float(metadata.get("threshold", 0.5)))
                predictions.append({
                    "window_number": index,
                    "start_seconds": round(start / sample_rate, 3),
                    "end_seconds": round((start + window) / sample_rate, 3),
                    "probability_positive": round(float(probability), 6),
                    "predicted_label": class_labels[label_index] if label_index < len(class_labels) else str(label_index),
                })
            result.update(status="predicted", reason=None, predictions=predictions,
                          average_probability=round(float(np.mean(probabilities)), 6),
                          class_labels=class_labels)
        except Exception:
            # Do not expose stack traces, file paths, or low-level TensorFlow details.
            result.update(status="error", reason="Model loading or inference failed. Check server logs and model files.")
        results.append(result)
    return results
