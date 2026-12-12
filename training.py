"""Dataset-specific raw EEG ResNet-1D training for SAM40 and EEGMAT."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
STATE_ROOT = Path(os.environ.get("MINDWAVE_DATA_DIR", str(ROOT))).expanduser()
DATA_ROOT = STATE_ROOT / "data"
MODEL_ROOT = STATE_ROOT / "models"
WINDOW_SECONDS = 2
HOP_SECONDS = 2
PREPROCESSING_VERSION = 2
ARCHITECTURES = {"resnet18_1d", "vgg16_1d", "densenet_1d"}


def safe_extract(archive: Path, destination: Path) -> int:
    destination = destination.resolve()
    total = 0
    count = 0
    with zipfile.ZipFile(archive) as zf:
        for item in zf.infolist():
            target = (destination / item.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError("The archive contains an unsafe path.")
            total += item.file_size
            count += 1
            if total > 2_000_000_000 or count > 20_000:
                raise ValueError("The expanded dataset exceeds the 2 GB / 20,000-file safety limit.")
        zf.extractall(destination)
    return count


def csv_channels(path: Path) -> tuple[np.ndarray, int, list[str]] | None:
    try:
        frame = pd.read_csv(path)
    except Exception:
        return None
    ignored = {"target", "label", "class", "timestamp", "time", "counter", "index", "unnamed: 0"}
    frame = frame.select_dtypes(include=[np.number])
    frame = frame.drop(columns=[c for c in frame if str(c).strip().lower() in ignored], errors="ignore")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
    if frame.shape[1] < 16 or frame.shape[1] > 40 or len(frame) < 256:
        return None
    values = frame.fillna(frame.median()).to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        return None
    return values, 128, [str(name).strip() for name in frame.columns]


def sam_label(path: Path) -> int | None:
    text = " ".join(part.lower() for part in path.parts)
    if any(tag in text for tag in ("relax", "rest", "baseline", "control")):
        return 0
    if any(tag in text for tag in ("arithmetic", "math", "stroop", "mirror", "stress", "task")):
        return 1
    return None


def participant_id(path: Path) -> str:
    match = re.search(r"(?:sub(?:ject)?[_-]?)0*(\d+)", "_".join(path.parts), re.I)
    return match.group(1) if match else path.stem


def load_sam40(root: Path):
    recordings = []
    for path in root.rglob("*.csv"):
        label = sam_label(path)
        parsed = csv_channels(path)
        if label is not None and parsed:
            values, fs, names = parsed
            recordings.append((values, label, participant_id(path), fs, names))
    # SAM40 releases may also contain filtered EEGLAB .set files or EDF exports.
    for path in list(root.rglob("*.set")):
        label = sam_label(path)
        if label is None:
            continue
        try:
            import mne
            raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose="ERROR")
            picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
            values = raw.get_data(picks=picks).T.astype(np.float32)
            if 16 <= values.shape[1] <= 40:
                recordings.append((values, label, participant_id(path), int(raw.info["sfreq"]), [raw.ch_names[i].strip() for i in picks]))
        except Exception:
            continue
    for path in root.rglob("*.vhdr"):
        label = sam_label(path)
        if label is None:
            continue
        try:
            import mne
            raw = mne.io.read_raw_brainvision(str(path), preload=True, verbose="ERROR")
            picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
            values = raw.get_data(picks=picks).T.astype(np.float32)
            if 16 <= values.shape[1] <= 40:
                recordings.append((values, label, participant_id(path), int(raw.info["sfreq"]), [raw.ch_names[i].strip() for i in picks]))
        except Exception:
            continue
    try:
        import pyedflib
        for path in root.rglob("*.edf"):
            label = sam_label(path)
            if label is None or re.match(r"Subject\d+_[12]\.edf$", path.name, re.I):
                continue
            reader = pyedflib.EdfReader(str(path))
            try:
                names, freqs = reader.getSignalLabels(), reader.getSampleFrequencies()
                picks = [i for i, name in enumerate(names) if not re.search(r"ecg|ekg|eog|emg|marker|trigger", name, re.I)]
                if 16 <= len(picks) <= 40 and len(set(float(freqs[i]) for i in picks)) == 1:
                    signals = [reader.readSignal(i).astype(np.float32) for i in picks]
                    values = np.column_stack(signals)
                    recordings.append((values, label, participant_id(path), int(freqs[picks[0]]), [names[i].strip() for i in picks]))
            finally:
                reader.close()
    except ImportError:
        pass
    return recordings


def load_eegmat(root: Path):
    try:
        import pyedflib
    except ImportError as exc:
        raise RuntimeError("EDF training needs PyEDFlib. Install requirements.txt and restart.") from exc
    recordings = []
    for path in root.rglob("Subject*_*.edf"):
        match = re.search(r"Subject(\d+)_([12])\.edf$", path.name, re.I)
        if not match:
            continue
        label = int(match.group(2) == "2")  # 0 background, 1 mental arithmetic
        reader = pyedflib.EdfReader(str(path))
        try:
            labels = reader.getSignalLabels()
            freqs = reader.getSampleFrequencies()
            chosen = [i for i, name in enumerate(labels) if not re.search(r"ecg|ekg|eog|emg|marker|trigger", name, re.I)]
            if len(chosen) < 16 or len(set(float(freqs[i]) for i in chosen)) != 1:
                continue
            fs = int(freqs[chosen[0]])
            signals = [reader.readSignal(i).astype(np.float32) for i in chosen]
            length = min(map(len, signals))
            values = np.column_stack([x[:length] for x in signals])
            recordings.append((values, label, match.group(1), fs, [labels[i].strip() for i in chosen]))
        finally:
            reader.close()
    return recordings


def build_examples(recordings):
    from signal_processing import preprocess
    xs, ys, groups = [], [], []
    for signal, label, group, fs, _channel_names in recordings:
        signal, _ = preprocess(signal, fs)
        window, hop = fs * WINDOW_SECONDS, fs * HOP_SECONDS
        for start in range(0, len(signal) - window + 1, hop):
            chunk = signal[start : start + window]
            # Remove per-window DC offset and scale each channel robustly.
            chunk = chunk - np.mean(chunk, axis=0, keepdims=True)
            scale = np.std(chunk, axis=0, keepdims=True)
            chunk = chunk / np.maximum(scale, 1e-6)
            xs.append(chunk.astype(np.float32))
            ys.append(label)
            groups.append(group)
    return np.asarray(xs, np.float32), np.asarray(ys, np.int32), np.asarray(groups)


def build_model(architecture: str, input_channels: int, sample_rate: int):
    if architecture not in ARCHITECTURES:
        raise ValueError("Choose ResNet18-1D, VGG16-1D, or DenseNet-1D.")
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("Model training requires TensorFlow. Install requirements.txt in Python 3.11 or 3.12.") from exc
    layers = tf.keras.layers
    inputs = layers.Input(shape=(WINDOW_SECONDS * sample_rate, input_channels))
    if architecture == "resnet18_1d":
        x = layers.Conv1D(64, 7, strides=2, padding="same", use_bias=False)(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling1D(3, strides=2, padding="same")(x)

        def block(tensor, filters, stride=1):
            shortcut = tensor
            value = layers.Conv1D(filters, 3, strides=stride, padding="same", use_bias=False)(tensor)
            value = layers.BatchNormalization()(value)
            value = layers.Activation("relu")(value)
            value = layers.Conv1D(filters, 3, padding="same", use_bias=False)(value)
            value = layers.BatchNormalization()(value)
            if stride != 1 or int(shortcut.shape[-1]) != filters:
                shortcut = layers.Conv1D(filters, 1, strides=stride, padding="same", use_bias=False)(shortcut)
                shortcut = layers.BatchNormalization()(shortcut)
            return layers.Activation("relu")(layers.Add()([shortcut, value]))

        for filters, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
            x = block(x, filters, stride)
            x = block(x, filters)
    elif architecture == "vgg16_1d":
        x = inputs
        for filters, count in ((64, 2), (128, 2), (256, 3), (512, 3), (512, 3)):
            for _ in range(count):
                x = layers.Conv1D(filters, 3, padding="same", use_bias=False)(x)
                x = layers.BatchNormalization()(x)
                x = layers.Activation("relu")(x)
            x = layers.MaxPooling1D(2, padding="same")(x)
    else:
        x = layers.Conv1D(64, 7, strides=2, padding="same", use_bias=False)(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling1D(3, strides=2, padding="same")(x)
        for block_index in range(3):
            for _ in range(3):
                value = layers.BatchNormalization()(x)
                value = layers.Activation("relu")(value)
                value = layers.Conv1D(96, 1, padding="same", use_bias=False)(value)
                value = layers.BatchNormalization()(value)
                value = layers.Activation("relu")(value)
                value = layers.Conv1D(24, 3, padding="same", use_bias=False)(value)
                x = layers.Concatenate()([x, value])
            if block_index < 2:
                filters = max(32, int(x.shape[-1]) // 2)
                x = layers.BatchNormalization()(x)
                x = layers.Activation("relu")(x)
                x = layers.Conv1D(filters, 1, padding="same", use_bias=False)(x)
                x = layers.AveragePooling1D(2, padding="same")(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs, name=architecture.upper())
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4), loss="binary_crossentropy", metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
    return model


def grouped_split(groups, labels, seed=42):
    from sklearn.model_selection import GroupShuffleSplit
    all_ids = np.arange(len(groups))
    first = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, held_idx = next(first.split(all_ids, labels, groups))
    second = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    val_rel, test_rel = next(second.split(held_idx, labels[held_idx], groups[held_idx]))
    return train_idx, held_idx[val_rel], held_idx[test_rel]


def train_archive(dataset: str, archive: Path, progress, architecture: str = "resnet18_1d"):
    if dataset not in {"sam40", "eegmat"} or architecture not in ARCHITECTURES:
        raise ValueError("Choose a supported dataset and model architecture.")
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f"{dataset}-", dir=DATA_ROOT))
    try:
        progress("extracting", 5, "Safely extracting the dataset archive")
        safe_extract(archive, stage)
        progress("reading", 12, "Finding labeled recordings and participant IDs")
        recordings = load_sam40(stage) if dataset == "sam40" else load_eegmat(stage)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    if len(recordings) < 6:
        raise ValueError("I couldn't find enough labeled EEG recordings. SAM40 needs task/relax CSV folders; EEGMAT needs SubjectXX_1.edf and SubjectXX_2.edf files.")
    channels = {r[0].shape[1] for r in recordings}
    rates = {r[3] for r in recordings}
    channel_schemas = {tuple(name.strip().casefold() for name in r[4]) for r in recordings}
    if len(channels) != 1 or len(rates) != 1 or len(channel_schemas) != 1:
        raise ValueError("Recordings in one training archive must share the same channel names, channel order, and sample rate.")
    fs = rates.pop()
    x, y, groups = build_examples(recordings)
    if len(np.unique(y)) != 2 or len(np.unique(groups)) < 6:
        raise ValueError("Training needs both classes and at least six distinct participants for a participant-wise split.")
    train_idx, val_idx, test_idx = grouped_split(groups, y)
    for name, indices in (("training", train_idx), ("validation", val_idx), ("test", test_idx)):
        if len(np.unique(y[indices])) < 2:
            raise ValueError(f"The participant-wise {name} split must contain both classes. Add more labeled participants and retry.")
    display_name = architecture.replace("_", "-").upper()
    progress("training", 20, f"Training {display_name} on {len(train_idx):,} windows; participants stay grouped between splits")
    model = build_model(architecture, next(iter(channels)), fs)
    import tensorflow as tf
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)]
    class_weight = {i: len(train_idx) / (2 * max(1, int(np.sum(y[train_idx] == i)))) for i in (0, 1)}
    history = model.fit(x[train_idx], y[train_idx], validation_data=(x[val_idx], y[val_idx]), epochs=50, batch_size=64, shuffle=True, class_weight=class_weight, callbacks=callbacks, verbose=0)
    progress("evaluating", 85, "Evaluating on held-out participants")
    probabilities = model.predict(x[test_idx], verbose=0).reshape(-1)
    predictions = (probabilities >= 0.5).astype(int)
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
    metrics = {
        "accuracy": round(float(accuracy_score(y[test_idx], predictions)), 4),
        "precision": round(float(precision_score(y[test_idx], predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y[test_idx], predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y[test_idx], predictions, zero_division=0)), 4),
        "auc": round(float(roc_auc_score(y[test_idx], probabilities)), 4) if len(np.unique(y[test_idx])) == 2 else None,
        "confusion_matrix": confusion_matrix(y[test_idx], predictions, labels=[0, 1]).tolist(),
        "test_windows": int(len(test_idx)), "participants": int(len(np.unique(groups))), "epochs": len(history.history["loss"]),
        "split": "80/10/10 participant-grouped; seed 42",
    }
    path = MODEL_ROOT / f"{dataset}_{architecture}.keras"
    meta_path = MODEL_ROOT / f"{dataset}_{architecture}.json"
    staged_model = MODEL_ROOT / f".{dataset}_{architecture}.staging.keras"
    staged_meta = MODEL_ROOT / f".{dataset}_{architecture}.staging.json"
    model.save(staged_model)
    metadata = {
        "dataset": dataset, "channels": int(next(iter(channels))), "channel_names": list(recordings[0][4]), "sample_rate": fs,
        "window_seconds": WINDOW_SECONDS, "hop_seconds": HOP_SECONDS,
        "preprocessing_version": PREPROCESSING_VERSION, "filter_hz": [0.5, 30.0],
        "model": architecture,
        "class_labels": ["Relax", "Task / stress"] if dataset == "sam40" else ["Background", "Mental arithmetic"],
        "threshold": 0.5, "metrics": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    staged_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(staged_model, path)
    os.replace(staged_meta, meta_path)
    progress("complete", 100, "Training and held-out participant evaluation complete")
    return metadata


def infer_dataset(filename: str) -> str:
    return "eegmat" if filename.lower().endswith(".edf") else "sam40"


def trained_model(dataset: str, architecture: str = "resnet18_1d"):
    model_file, meta_file = MODEL_ROOT / f"{dataset}_{architecture}.keras", MODEL_ROOT / f"{dataset}_{architecture}.json"
    if architecture == "resnet18_1d" and not model_file.exists():
        model_file, meta_file = MODEL_ROOT / f"{dataset}.keras", MODEL_ROOT / f"{dataset}.json"
    if not model_file.exists() or not meta_file.exists():
        return None, None
    metadata = json.loads(meta_file.read_text(encoding="utf-8"))
    if metadata.get("preprocessing_version") != PREPROCESSING_VERSION:
        return None, None
    import tensorflow as tf
    return tf.keras.models.load_model(model_file), metadata

