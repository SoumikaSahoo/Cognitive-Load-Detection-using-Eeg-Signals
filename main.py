"""FastAPI application entry point for NeuroLoad's EEG analysis dashboard."""
from __future__ import annotations

import hmac
import logging
import os
import tempfile
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from eeg_io import EEGInputError, load_recording
from model_service import MODEL_NAMES, model_inventory, predict_available
from signal_processing import analyze_signal, preprocess

logger = logging.getLogger("neuroload")
ROOT = Path(__file__).parent
STATIC_ROOT = ROOT / "static"
ON_VERCEL = os.environ.get("VERCEL") == "1"
MAX_UPLOAD_BYTES = 4_200_000 if ON_VERCEL else 20 * 1024 * 1024
MAX_DATASET_BYTES = 400 * 1024 * 1024
TRAINING_TOKEN = os.environ.get("TRAINING_API_TOKEN", "")
TRAINING_ENABLED = (not ON_VERCEL and os.environ.get("ENABLE_TRAINING", "").lower() == "true"
                    and len(TRAINING_TOKEN) >= 24)
MAX_SAVED_RESULTS = 32
RESULTS: OrderedDict[str, dict] = OrderedDict()
TRAINING_JOBS: dict[str, dict] = {}

DATASETS = {
    "sam40": {
        "key": "sam40", "name": "SAM 40", "url": "https://www.sciencedirect.com/science/article/pii/S2352340921010465",
        "format": "32-channel CSV / EEGLAB", "recordings": "40 participants · relax, arithmetic, Stroop, mirror tasks",
        "citation": "Ghosh et al., Data in Brief (2022), DOI 10.1016/j.dib.2021.107772",
        "classes": ["Relax", "Task / stress"],
    },
    "eegmat": {
        "key": "eegmat", "name": "EEGMAT · PhysioNet", "url": "https://physionet.org/content/eegmat/1.0.0/",
        "format": "23-channel EDF", "recordings": "36 participants · before and during mental arithmetic",
        "citation": "Zyma et al., Data (2019), DOI 10.3390/data4010014",
        "classes": ["Background", "Mental arithmetic"],
    },
}

app = FastAPI(title="NeuroLoad EEG Analysis API", version="2.0.0",
              description="EEG signal summaries and optional dataset-specific model inference.")
app.mount("/static", StaticFiles(directory=STATIC_ROOT), name="static")


def _prune_results() -> None:
    now = datetime.now(timezone.utc).timestamp()
    for key, item in list(RESULTS.items()):
        if now - item["stored_at"] > 1800:
            RESULTS.pop(key, None)
    while len(RESULTS) > MAX_SAVED_RESULTS:
        RESULTS.popitem(last=False)


def _store_result(payload: dict) -> None:
    _prune_results()
    RESULTS[payload["analysis_id"]] = {"stored_at": datetime.now(timezone.utc).timestamp(), "payload": payload}
    RESULTS.move_to_end(payload["analysis_id"])
    _prune_results()


def _dataset_for(filename: str, requested: str) -> str:
    suffix = Path(filename).suffix.lower()
    inferred = "eegmat" if suffix == ".edf" else "sam40"
    if requested != "auto" and requested != inferred:
        raise HTTPException(400, "Choose EEGMAT for EDF files or SAM40 for CSV files. The datasets have different formats and labels.")
    return inferred


def _analyze_bytes(filename: str, content: bytes, sample_rate: int, dataset: str = "auto") -> dict:
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Recording must be smaller than {MAX_UPLOAD_BYTES / 1_000_000:.1f} MB on this deployment.")
    dataset_key = _dataset_for(filename, dataset)
    try:
        recording = load_recording(filename, content, sample_rate)
        filtered, filter_warnings = preprocess(recording.data, recording.sample_rate)
        signal_summary = analyze_signal(filtered, recording.sample_rate)
    except EEGInputError as exc:
        raise HTTPException(400, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        logger.exception("EEG analysis failed for an uploaded recording")
        raise HTTPException(500, "Analysis failed unexpectedly. Check that the file is a valid EEG recording and try again.") from exc

    warnings = list(recording.warnings) + filter_warnings + signal_summary.pop("warnings")
    models = predict_available(dataset_key, filtered, recording.sample_rate, recording.channels)
    analysis_id = uuid4().hex
    window_analysis = signal_summary.pop("windows")
    payload = {
        "analysis_id": analysis_id,
        "status": "completed",
        "recording": {
            "filename": Path(filename or "recording").name,
            "format": Path(filename or "").suffix.lower().lstrip("."),
            "samples": int(recording.data.shape[0]),
            "channels": int(recording.data.shape[1]),
            "channel_names": recording.channels,
            "sample_rate_hz": recording.sample_rate,
            "duration_seconds": round(recording.data.shape[0] / recording.sample_rate, 3),
            "signal_units": recording.units,
        },
        "dataset": DATASETS[dataset_key],
        "analysis": signal_summary,
        "window_analysis": window_analysis,
        "model_predictions": models,
        "warnings": warnings,
        "limitations": [
            "The proxy score is a within-recording exploratory signal index, not a validated cognitive-load or stress measurement.",
            "A deep-learning output is returned only for a locally trained, installed, compatible model. Paper results are not live predictions.",
            "EEG signal filtering is not artifact removal. Suspect windows are flagged for review and retained in the signal summary.",
        ],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _store_result(payload)
    return payload


@app.get("/")
def home():
    return FileResponse(STATIC_ROOT / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok", "service": "NeuroLoad", "api_version": app.version,
        "platform": "vercel" if ON_VERCEL else "self_hosted",
        "max_upload_bytes": MAX_UPLOAD_BYTES,
        "training_enabled": TRAINING_ENABLED,
        "training_architectures": sorted(MODEL_NAMES) if TRAINING_ENABLED else [],
    }


@app.get("/api/datasets")
def datasets():
    return {"datasets": list(DATASETS.values())}


@app.get("/api/models")
def models(dataset: str = Query("auto", pattern="^(auto|sam40|eegmat)$")):
    keys = ("sam40", "eegmat") if dataset == "auto" else (dataset,)
    return {"models": {key: model_inventory(key) for key in keys}}


@app.post("/api/upload")
async def upload_info(file: UploadFile = File(...), sample_rate: int = Query(128, ge=64, le=2048)):
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Recording must be smaller than {MAX_UPLOAD_BYTES / 1_000_000:.1f} MB.")
    try:
        recording = load_recording(file.filename or "", content, sample_rate)
    except EEGInputError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {
        "filename": Path(file.filename or "recording").name,
        "format": Path(file.filename or "").suffix.lower().lstrip("."),
        "samples": int(recording.data.shape[0]), "channels": recording.channels,
        "sample_rate_hz": recording.sample_rate,
        "duration_seconds": round(recording.data.shape[0] / recording.sample_rate, 3),
        "signal_units": recording.units, "warnings": recording.warnings,
    }


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), sample_rate: int = Query(128, ge=64, le=2048),
                  dataset: str = Query("auto", pattern="^(auto|sam40|eegmat)$")):
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    return _analyze_bytes(file.filename or "", content, sample_rate, dataset)


@app.post("/api/preprocess")
async def preprocess_endpoint(file: UploadFile = File(...), sample_rate: int = Query(128, ge=64, le=2048)):
    """Validate and describe preprocessing without returning raw EEG samples."""
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Recording must be smaller than {MAX_UPLOAD_BYTES / 1_000_000:.1f} MB.")
    try:
        recording = load_recording(file.filename or "", content, sample_rate)
        filtered, warnings = preprocess(recording.data, recording.sample_rate)
    except EEGInputError as exc:
        raise HTTPException(400, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {
        "status": "preprocessed", "filename": Path(file.filename or "recording").name,
        "sampling_frequency_hz": recording.sample_rate, "channels": recording.channels,
        "samples": int(filtered.shape[0]), "duration_seconds": round(filtered.shape[0] / recording.sample_rate, 3),
        "filter": {"type": "Butterworth band-pass", "low_hz": 0.5, "high_hz": 30.0, "zero_phase": True},
        "artifact_policy": "Non-finite samples are safely handled during loading; amplitude outliers are flagged in analysis and retained; ICA is not applied.",
        "warnings": recording.warnings + warnings,
    }


@app.get("/api/results/{analysis_id}")
def get_result(analysis_id: str):
    _prune_results()
    entry = RESULTS.get(analysis_id)
    if not entry:
        raise HTTPException(404, "Analysis result has expired or is unavailable on this server instance. Run the analysis again.")
    return entry["payload"]


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), sample_rate: int = Query(128, ge=64, le=2048),
                  dataset: str = Query("auto", pattern="^(auto|sam40|eegmat)$")):
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    payload = _analyze_bytes(file.filename or "", content, sample_rate, dataset)
    return {"analysis_id": payload["analysis_id"], "model_predictions": payload["model_predictions"],
            "recording": payload["recording"], "limitations": payload["limitations"]}


def _run_training_job(job_id: str, dataset: str, architecture: str, archive_path: Path):
    job = TRAINING_JOBS[job_id]
    def progress(status, percent, message):
        job.update({"status": status, "percent": percent, "message": message})
    try:
        from training import train_archive
        job["result"] = train_archive(dataset, archive_path, progress, architecture)
    except Exception:
        logger.exception("Dataset model training failed")
        job.update({"status": "failed", "message": "Training failed. Check server logs and dataset labels, formats, and participant IDs."})
    finally:
        archive_path.unlink(missing_ok=True)


@app.post("/api/train", status_code=202)
async def train(background_tasks: BackgroundTasks,
                dataset: str = Query(..., pattern="^(sam40|eegmat)$"),
                architecture: str = Query("resnet18_1d", pattern="^(vgg16_1d|resnet18_1d|densenet_1d)$"),
                file: UploadFile = File(...),
                authorization: str | None = Header(default=None)):
    if not TRAINING_ENABLED:
        raise HTTPException(501, "Dataset training is disabled. Configure ENABLE_TRAINING=true and TRAINING_API_TOKEN on a persistent local/Docker host.")
    supplied = authorization.removeprefix("Bearer ") if authorization else ""
    if not hmac.compare_digest(supplied, TRAINING_TOKEN):
        raise HTTPException(401, "A valid training API token is required.")
    if Path(file.filename or "").suffix.lower() != ".zip":
        raise HTTPException(400, "Upload the dataset archive as a .zip file.")
    content = await file.read(MAX_DATASET_BYTES + 1)
    if len(content) > MAX_DATASET_BYTES:
        raise HTTPException(413, "Dataset archive must be smaller than 400 MB.")
    try:
        import tensorflow  # noqa: F401
        import sklearn  # noqa: F401
        if dataset == "eegmat":
            import pyedflib  # noqa: F401
    except ImportError as exc:
        raise HTTPException(503, "Training dependencies are missing. Install requirements-training.txt on Python 3.11 or 3.12.") from exc
    data_dir = Path(os.environ.get("MINDWAVE_DATA_DIR", str(ROOT))).expanduser() / "training_uploads"
    data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = data_dir / f"{uuid4().hex}.zip"
    archive_path.write_bytes(content)
    job_id = uuid4().hex
    TRAINING_JOBS[job_id] = {"id": job_id, "dataset": dataset, "architecture": architecture,
                             "status": "queued", "percent": 0, "message": "Waiting to start"}
    background_tasks.add_task(_run_training_job, job_id, dataset, architecture, archive_path)
    return {"job_id": job_id, "status": "queued", "dataset": dataset, "architecture": architecture}


@app.get("/api/training/{job_id}")
def training_status(job_id: str, authorization: str | None = Header(default=None)):
    supplied = authorization.removeprefix("Bearer ") if authorization else ""
    if not TRAINING_ENABLED or not hmac.compare_digest(supplied, TRAINING_TOKEN):
        raise HTTPException(401, "Training status requires the configured training API token.")
    job = TRAINING_JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Training job was not found. Start a new training run.")
    return job
