"""Validated readers for the EEG file formats supported by NeuroLoad."""
from __future__ import annotations

import io
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


class EEGInputError(ValueError):
    """A safe, user-facing input validation error."""


@dataclass
class EEGRecording:
    data: np.ndarray
    sample_rate: int
    channels: list[str]
    units: str = "unknown"
    warnings: list[str] = field(default_factory=list)


_IGNORED_COLUMNS = {
    "target", "label", "class", "timestamp", "time", "counter", "index",
    "unnamed: 0", "marker", "trigger", "stim", "status",
    "condition", "task", "subject", "subject_id", "participant", "participant_id",
    "trial", "epoch", "y",
}
_NON_EEG = re.compile(r"(?:ecg|ekg|eog|emg|marker|trigger|stim|status)", re.I)


def _validate_matrix(data: np.ndarray, sample_rate: int, channels: list[str], units: str,
                     warnings: list[str]) -> EEGRecording:
    if sample_rate < 64 or sample_rate > 2048:
        raise EEGInputError("Sampling frequency must be between 64 and 2048 Hz so the 30 Hz band can be represented.")
    if data.ndim != 2 or data.shape[0] < sample_rate:
        raise EEGInputError("The recording needs at least one second of samples.")
    if data.shape[1] == 0:
        raise EEGInputError("No EEG channels were found in the recording.")
    if data.shape[1] > 128:
        raise EEGInputError("More than 128 signal channels were found. Remove non-EEG columns and retry.")
    if not np.isfinite(data).all():
        raise EEGInputError("The recording contains values that could not be interpreted as numeric EEG samples.")
    return EEGRecording(np.asarray(data, dtype=np.float64), int(sample_rate), channels, units, warnings)


def _is_metadata_column(name: object) -> bool:
    normalized = str(name).strip().lower()
    if normalized in _IGNORED_COLUMNS:
        return True
    return bool(re.match(r"^(?:target|label|class|timestamp|time|counter|index|marker|trigger|stim|status|condition|task|subject|participant|trial|epoch|y)(?:[_\s-])", normalized))


def read_csv(content: bytes, sample_rate: int) -> EEGRecording:
    try:
        frame = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise EEGInputError("Could not read the CSV. Check that it has a header row and comma-separated samples.") from exc
    if frame.empty:
        raise EEGInputError("The CSV contains no samples.")

    candidates = frame.drop(columns=[column for column in frame.columns if _is_metadata_column(column)], errors="ignore")
    # Coerce sample-level parse failures to missing values instead of dropping an entire
    # channel merely because one cell contains text or an invalid numeric token.
    numeric = candidates.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    numeric = numeric.dropna(axis=1, how="all")
    if numeric.shape[1] == 0:
        raise EEGInputError("No numeric EEG channels found. Use one numeric column per EEG channel.")

    missing = int(numeric.isna().sum().sum())
    warnings: list[str] = []
    if missing:
        warnings.append(f"{missing} missing or infinite CSV values were replaced with their channel median.")
        numeric = numeric.fillna(numeric.median())
    channels = [str(column).strip() or f"Channel {index + 1}"
                for index, column in enumerate(numeric.columns)]
    return _validate_matrix(numeric.to_numpy(dtype=np.float64), sample_rate, channels,
                            "as provided in CSV", warnings)


def read_edf(content: bytes) -> EEGRecording:
    try:
        import pyedflib
    except ImportError as exc:
        raise EEGInputError("EDF support is unavailable on this server. Install the app requirements and restart it.") from exc

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".edf", delete=False) as temp_file:
            temp_file.write(content)
            temp_path = temp_file.name
        reader = pyedflib.EdfReader(temp_path)
        try:
            labels = reader.getSignalLabels()
            frequencies = reader.getSampleFrequencies()
            eeg_indices = [index for index, label in enumerate(labels) if not _NON_EEG.search(label)]
            if not eeg_indices:
                raise EEGInputError("No EEG channels were found in this EDF file.")
            rates = {float(frequencies[index]) for index in eeg_indices}
            if len(rates) != 1:
                raise EEGInputError("EEG channels in this EDF use different sample rates. Resample them consistently before uploading.")
            rate = next(iter(rates))
            if not rate.is_integer():
                raise EEGInputError("EDF sample rate must be a whole number of samples per second.")
            sample_rate = int(rate)
            lengths = [reader.getNSamples()[index] for index in eeg_indices]
            if len(set(lengths)) != 1:
                raise EEGInputError("EEG channels in this EDF have different lengths and cannot be aligned safely.")
            signals = [reader.readSignal(index) for index in eeg_indices]
            data = np.column_stack(signals)
            units = reader.getPhysicalDimension(eeg_indices[0]).strip() or "EDF physical units"
            channel_names = [labels[index].strip() or f"EEG {position + 1}"
                             for position, index in enumerate(eeg_indices)]
        finally:
            reader.close()
    except EEGInputError:
        raise
    except Exception as exc:
        raise EEGInputError("Could not read this EDF file. Check that it is a valid EEG recording.") from exc
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)

    return _validate_matrix(data, sample_rate, channel_names, units, [])


def load_recording(filename: str, content: bytes, sample_rate: int = 128) -> EEGRecording:
    suffix = Path(filename or "").suffix.lower()
    if suffix == ".csv":
        return read_csv(content, sample_rate)
    if suffix == ".edf":
        return read_edf(content)
    raise EEGInputError("Upload an EEG recording as a .csv or .edf file.")
