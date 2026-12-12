# NeuroLoad EEG Analysis

NeuroLoad is a research prototype for uploading EEG CSV or EDF files, reviewing filtered signals and frequency-band measurements, and viewing a within-recording exploratory proxy. It does not provide a validated cognitive-load or clinical measurement.

## Deploy on Vercel

Use the repository root as the Vercel project Root Directory. Vercel detects the FastAPI application in `main.py`; `vercel.json` includes the static assets in the function bundle.

Vercel uploads are limited to 4.2 MB. Model training is disabled on Vercel. No EEG datasets or trained model weights are included. A model prediction appears only after compatible weights and metadata have been trained and installed.

## Run locally

Use Python 3.11 or 3.12:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000`; API documentation is at `/docs`.

## Signal handling

EDF sampling rates come from the file header. CSV sampling rates are chosen by the user. The backend applies a zero-phase 0.5–30 Hz filter, uses one-second windows with 50% overlap, calculates theta, alpha, and beta band power and ratios, and flags relative amplitude outliers.

The proxy combines log-transformed theta/alpha and beta/alpha ratios, robustly normalizes the results within each recording, and maps them to 0–100 for display. It is not a model probability, calibrated scale, or validated threshold. Proxy scores should not be compared across recordings.


The dashboard's yes/no stress-related flag is an exploratory rule: Yes when at least one one-second window reaches the relative High proxy band (score ≥65), otherwise No. It is not validated against stress ground truth and cannot determine whether a person is actually stressed. No trained stress model weights are included.

