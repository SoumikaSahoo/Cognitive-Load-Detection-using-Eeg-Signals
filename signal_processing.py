"""EEG filtering, quality flags, band power, windows, and exploratory score."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch


BANDS = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}
WINDOW_SECONDS = 1.0
OVERLAP = 0.5
PROXY_DEFINITION = (
    "Within-recording exploratory index: logistic transform of a robust z-score of "
    "log1p(theta/alpha) + log1p(beta/alpha); centered by the recording median and "
    "scaled by 1.4826*MAD with a 0.15 minimum scale. It is not a validated cognitive-load or stress measure."
)


def preprocess(data: np.ndarray, sample_rate: int) -> tuple[np.ndarray, list[str]]:
    """Clean invalid samples upstream and apply a zero-phase 0.5-30 Hz Butterworth filter.

    No ICA component is removed. Without reference channels and validated component
    labels, automatically subtracting ICA components would risk deleting EEG activity.
    """
    if sample_rate <= 60:
        raise ValueError("Sampling frequency must be greater than 60 Hz for a 0.5-30 Hz band-pass filter.")
    values = np.asarray(data, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Signal must be a finite samples-by-channels matrix.")
    if values.shape[0] < sample_rate:
        raise ValueError("The recording needs at least one second of samples.")

    sos = butter(4, (0.5, 30.0), btype="bandpass", fs=sample_rate, output="sos")
    try:
        filtered = sosfiltfilt(sos, values, axis=0)
    except ValueError as exc:
        raise ValueError("The recording is too short for stable zero-phase filtering.") from exc

    warnings: list[str] = []
    flat_channels = np.flatnonzero(np.std(filtered, axis=0) <= np.finfo(float).eps)
    if flat_channels.size:
        warnings.append(f"{flat_channels.size} flat channel(s) were detected; they remain in the output and were not treated as brain activity.")
    return filtered, warnings


def _band_power(segment: np.ndarray, sample_rate: int, low: float, high: float) -> float:
    frequencies, density = welch(segment, fs=sample_rate, window="hann",
                                 nperseg=len(segment), noverlap=0,
                                 detrend="constant", scaling="density")
    mask = (frequencies >= low) & (frequencies < high)
    if not np.any(mask):
        return 0.0
    # Integrate the PSD bins; resulting power uses the square of the input units.
    return float(np.sum(density[mask]) * (sample_rate / len(segment)))


def _artifact_flags(data: np.ndarray, sample_rate: int, starts: list[int], window: int) -> list[bool]:
    if len(starts) < 4:
        return [False] * len(starts)
    peak_to_peak = np.asarray([
        np.ptp(data[start:start + window], axis=0) for start in starts
    ])
    median = np.median(peak_to_peak, axis=0)
    mad = np.median(np.abs(peak_to_peak - median), axis=0)
    scale = np.maximum(1.4826 * mad, np.maximum(np.abs(median) * 1e-6, 1e-12))
    return [bool(np.any(row > median + 8.0 * scale)) for row in peak_to_peak]


def analyze_signal(data: np.ndarray, sample_rate: int) -> dict:
    """Return overlapping window-level spectral measurements and cautious proxy scores."""
    window = int(round(sample_rate * WINDOW_SECONDS))
    hop = max(1, int(round(window * (1.0 - OVERLAP))))
    starts = list(range(0, len(data) - window + 1, hop))
    if not starts:
        raise ValueError("Not enough samples for a one-second analysis window.")

    flags = _artifact_flags(data, sample_rate, starts, window)
    rows: list[dict] = []
    for number, start in enumerate(starts, start=1):
        segment = data[start:start + window]
        channel_bands = np.asarray([
            [_band_power(channel, sample_rate, low, high) for low, high in BANDS.values()]
            for channel in segment.T
        ])
        theta, alpha, beta = np.mean(channel_bands, axis=0)
        rows.append({
            "window_number": number,
            "start_seconds": round(start / sample_rate, 3),
            "end_seconds": round((start + window) / sample_rate, 3),
            "theta_power": float(theta), "alpha_power": float(alpha), "beta_power": float(beta),
            "theta_alpha": float(theta / max(alpha, 1e-20)),
            "beta_alpha": float(beta / max(alpha, 1e-20)),
            "artifact_flag": flags[number - 1],
        })

    raw = np.log1p([row["theta_alpha"] for row in rows]) + np.log1p([row["beta_alpha"] for row in rows])
    center = float(np.median(raw))
    mad_scale = 1.4826 * float(np.median(np.abs(raw - center)))
    z = (raw - center) / max(mad_scale, 0.15)
    scores = 100.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))
    for row, score in zip(rows, scores):
        row["proxy_score"] = round(float(score), 1)
        row["relative_level"] = "High" if score >= 65 else "Elevated" if score >= 55 else "Baseline"

    artifact_count = int(sum(flags))
    high_proxy_windows = int(sum(row["relative_level"] == "High" for row in rows))
    warnings = []
    if artifact_count:
        warnings.append(f"{artifact_count} of {len(rows)} windows had unusually large peak-to-peak amplitudes; flagged for review, not removed.")
    return {
        "windows": rows,
        "window_count": len(rows),
        "average_proxy_score": round(float(np.mean(scores)), 1),
        "high_proxy_windows": high_proxy_windows,
        "exploratory_stress_indicator": {
            "result": "Yes" if high_proxy_windows else "No",
            "high_proxy_windows": high_proxy_windows,
            "total_windows": len(rows),
            "rule": "Yes means at least one analysis window reached the relative High proxy band (score >= 65); No means none did.",
            "limitation": "This is an unvalidated within-recording signal flag. It cannot establish whether the person is stressed.",
        },
        "mean_theta_alpha": round(float(np.mean([row["theta_alpha"] for row in rows])), 4),
        "mean_beta_alpha": round(float(np.mean([row["beta_alpha"] for row in rows])), 4),
        "artifact_windows": artifact_count,
        "warnings": warnings,
        "score_definition": PROXY_DEFINITION,
        "window_seconds": WINDOW_SECONDS,
        "overlap_fraction": OVERLAP,
        "bands_hz": {name: [low, high] for name, (low, high) in BANDS.items()},
    }

