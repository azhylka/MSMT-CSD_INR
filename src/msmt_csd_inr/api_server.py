#!/usr/bin/env python3
"""FastAPI server for Image INR — inference **and** training.

Inference endpoints
-------------------
POST /predict
    Evaluate the loaded model at caller-supplied coordinates (single batch).

POST /predict/chunked
    Same as /predict but splits the coordinate list into parallel chunks
    — useful for very large requests on multi-core CPU machines.

GET  /model_info
    Model configuration, coordinate dimensionality, normalization stats.

GET  /health
    Liveness probe.

Training endpoints
------------------
POST /train
    Upload an image (or NIfTI volume) together with hyper-parameters as
    multipart/form-data.  Training runs in a background thread and a
    ``job_id`` is returned immediately.

GET  /train
    List all training jobs and their current status.

GET  /train/{job_id}
    Detailed status for one job, including per-epoch progress.

GET  /train/{job_id}/model
    Download the finished ``.pt`` checkpoint (only when status=completed).

POST /train/{job_id}/load
    Load the completed checkpoint into the inference engine, replacing the
    currently active model.

DELETE /train/{job_id}
    Cancel a running job (best-effort) and remove all temporary files.

Usage
-----
# Start the server (GPU auto-detected)
python api_server.py --model output/model.pt

# Start without a pre-loaded model (use /train to produce one, then /train/{id}/load)
python api_server.py

# Explicit device / port / thread-pool size
python api_server.py --model output/model.pt --device cpu --port 8080 --workers 4

# Using uvicorn directly (for production)
MODEL_PATH=output/model.pt uvicorn api_server:app --host 0.0.0.0 --port 8000
"""

import argparse
import asyncio
import dataclasses
import os
import shutil
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import torch
import uvicorn
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, field_validator

from .image_inr_model import ImageINR
from .train_image import TrainConfig, train as _run_train

# ---------------------------------------------------------------------------
# Global inference state (populated at startup or via /train/{id}/load)
# ---------------------------------------------------------------------------

_model: ImageINR = None
_device: str = None
_checkpoint_meta: dict = {}
_infer_executor: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=4)

# ---------------------------------------------------------------------------
# Global training state
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class _TrainJob:
    job_id: str
    status: str          # "queued" | "running" | "completed" | "failed"
    progress: dict       # {epoch, total_epochs, loss, lr}
    work_dir: Path
    checkpoint_path: Optional[Path] = None
    error: Optional[str] = None
    created_at: str = dataclasses.field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


_train_jobs: dict[str, _TrainJob] = {}
_train_pool: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=2)
_jobs_lock = threading.Lock()

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Image INR API",
    description=(
        "Train Implicit Neural Representations on images / NIfTI volumes "
        "and query them at arbitrary coordinates."
    ),
    version="2.0.0",
)

# ---------------------------------------------------------------------------
# Pydantic schemas — inference
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    coordinates: List[List[float]]

    @field_validator("coordinates")
    @classmethod
    def check_non_empty(cls, v):
        if not v:
            raise ValueError("coordinates must not be empty")
        return v


class PredictResponse(BaseModel):
    predictions: List[List[float]]
    shape: List[int]
    inverted: bool = False


class ModelInfoResponse(BaseModel):
    in_dim: int
    out_channels: int
    image_shape: List[int]
    ndim: int
    source_image: str
    device: str
    normalized: bool
    value_offset: float
    value_scale: float
    linear_output: bool
    model_config_: dict


# ---------------------------------------------------------------------------
# Pydantic schemas — training
# ---------------------------------------------------------------------------

class TrainJobResponse(BaseModel):
    job_id: str
    status: str
    progress: dict
    checkpoint_path: Optional[str]
    error: Optional[str]
    created_at: str


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def _infer_batch(coords_tensor: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return _model(coords_tensor.to(_device)).cpu()


def _infer_coords(coords: List[List[float]]) -> torch.Tensor:
    t = torch.tensor(coords, dtype=torch.float32)
    return _infer_batch(t)


def _infer_chunked(coords: List[List[float]], chunk_size: int) -> torch.Tensor:
    tensor = torch.tensor(coords, dtype=torch.float32)
    chunks = tensor.split(chunk_size)
    futures = [_infer_executor.submit(_infer_batch, chunk) for chunk in chunks]
    return torch.cat([f.result() for f in futures], dim=0)


def _apply_inverse_norm(result: torch.Tensor) -> torch.Tensor:
    scale = _checkpoint_meta.get("value_scale", 1.0)
    offset = _checkpoint_meta.get("value_offset", 0.0)
    return result * scale + offset


def _validate_coords(coords: List[List[float]]) -> None:
    expected_dim = _checkpoint_meta["model_config"]["in_dim"]
    for i, coord in enumerate(coords):
        if len(coord) != expected_dim:
            raise HTTPException(
                status_code=422,
                detail=f"Coordinate {i} has {len(coord)} element(s); "
                       f"model expects {expected_dim}.",
            )


# ---------------------------------------------------------------------------
# Model loading helper (shared by startup and /train/{id}/load)
# ---------------------------------------------------------------------------

def _load_model(checkpoint_path: str, device: str | None) -> None:
    global _model, _device, _checkpoint_meta

    _device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=_device, weights_only=False)

    _checkpoint_meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}

    _model = ImageINR(**ckpt["model_config"]).to(_device)
    _model.load_state_dict(ckpt["model_state_dict"])
    _model.eval()

    cfg = ckpt["model_config"]
    print(f"[api_server] Model loaded on {_device}")
    print(f"[api_server] in_dim={cfg['in_dim']}, out_channels={cfg['out_channels']}, "
          f"linear_output={cfg.get('linear_output', False)}")
    print(f"[api_server] normalized={ckpt.get('normalized', True)}, "
          f"value_offset={ckpt.get('value_offset', 0.0):.4g}, "
          f"value_scale={ckpt.get('value_scale', 1.0):.4g}")


# ---------------------------------------------------------------------------
# Training background worker
# ---------------------------------------------------------------------------

def _run_training_job(job_id: str, cfg: TrainConfig) -> None:
    """Execute training in a thread-pool thread, updating the job record."""
    with _jobs_lock:
        _train_jobs[job_id].status = "running"

    def on_progress(epoch: int, total: int, loss: float, lr: float) -> None:
        _train_jobs[job_id].progress = {
            "epoch": epoch,
            "total_epochs": total,
            "loss": loss,
            "lr": lr,
        }

    try:
        ckpt_path = _run_train(cfg, progress_callback=on_progress)
        with _jobs_lock:
            _train_jobs[job_id].checkpoint_path = ckpt_path
            _train_jobs[job_id].status = "completed"
    except Exception as exc:
        with _jobs_lock:
            _train_jobs[job_id].status = "failed"
            _train_jobs[job_id].error = str(exc)


# ---------------------------------------------------------------------------
# Inference routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "device": _device,
    }


@app.get("/model_info", response_model=ModelInfoResponse)
async def model_info():
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    meta = _checkpoint_meta
    cfg = meta["model_config"]
    return ModelInfoResponse(
        in_dim=cfg["in_dim"],
        out_channels=cfg["out_channels"],
        image_shape=meta.get("image_shape", []),
        ndim=meta.get("ndim", cfg["in_dim"]),
        source_image=meta.get("source_image", ""),
        device=_device,
        normalized=meta.get("normalized", True),
        value_offset=meta.get("value_offset", 0.0),
        value_scale=meta.get("value_scale", 1.0),
        linear_output=cfg.get("linear_output", False),
        model_config_=cfg,
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest, invert_normalization: bool = False):
    """Evaluate the model at all provided coordinates in a single batch.

    Coordinates must be normalized to [-1, 1] along each spatial axis.
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    _validate_coords(request.coordinates)
    loop = asyncio.get_event_loop()
    result: torch.Tensor = await loop.run_in_executor(
        _infer_executor, _infer_coords, request.coordinates
    )
    if invert_normalization:
        result = _apply_inverse_norm(result)
    return PredictResponse(
        predictions=result.tolist(),
        shape=list(result.shape),
        inverted=invert_normalization,
    )


@app.post("/predict/chunked", response_model=PredictResponse)
async def predict_chunked(
    request: PredictRequest,
    chunk_size: int = 1024,
    invert_normalization: bool = False,
):
    """Evaluate the model using parallel chunks — efficient on multi-core CPU."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    _validate_coords(request.coordinates)
    loop = asyncio.get_event_loop()
    result: torch.Tensor = await loop.run_in_executor(
        _infer_executor, _infer_chunked, request.coordinates, chunk_size
    )
    if invert_normalization:
        result = _apply_inverse_norm(result)
    return PredictResponse(
        predictions=result.tolist(),
        shape=list(result.shape),
        inverted=invert_normalization,
    )


# ---------------------------------------------------------------------------
# Training routes
# ---------------------------------------------------------------------------

@app.post("/train", response_model=TrainJobResponse, status_code=202)
async def start_training(
    file: UploadFile,
    epochs: int = Form(100),
    lr: float = Form(1e-3),
    batch_size: int = Form(32768),
    hidden_dim: int = Form(256),
    n_layers: int = Form(4),
    lpos: int = Form(256),
    sigma: float = Form(10.0),
    no_gaussian: bool = Form(False),
    # "true" / "false" / omit for auto-detect
    normalize: Optional[str] = Form(None),
    # true / false / omit for auto-detect
    linear_output: Optional[bool] = Form(None),
    device: Optional[str] = Form(None),
    checkpoint_name: str = Form("model.pt"),
    amp: bool = Form(True),
    compile_model: bool = Form(False),
):
    """Upload an image file and start training an INR in the background.

    All hyper-parameter fields are optional — sensible defaults are used when
    omitted.  For 4-D NIfTI / SH / FOD volumes, ``normalize`` and
    ``linear_output`` are auto-configured if not supplied.

    Returns a ``job_id`` that can be used to poll ``GET /train/{job_id}``.
    """
    job_id = str(uuid.uuid4())
    work_dir = Path(tempfile.mkdtemp(prefix=f"inr_{job_id[:8]}_"))

    # Save the uploaded file
    input_dir = work_dir / "input"
    input_dir.mkdir()
    filename = file.filename or "input_image"
    saved_path = input_dir / filename
    with open(saved_path, "wb") as fh:
        shutil.copyfileobj(file.file, fh)

    # Parse the nullable normalize flag (Form doesn't natively handle Optional[bool])
    norm_flag: Optional[bool] = None
    if normalize is not None:
        norm_flag = normalize.strip().lower() not in ("false", "0", "no")

    cfg = TrainConfig(
        image=str(saved_path),
        output=str(work_dir / "output"),
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        lpos=lpos,
        sigma=sigma,
        no_gaussian=no_gaussian,
        normalize=norm_flag,
        linear_output=linear_output,
        device=device,
        checkpoint_name=checkpoint_name,
        amp=amp,
        compile_model=compile_model,
    )

    job = _TrainJob(
        job_id=job_id,
        status="queued",
        progress={},
        work_dir=work_dir,
    )
    with _jobs_lock:
        _train_jobs[job_id] = job

    _train_pool.submit(_run_training_job, job_id, cfg)

    return _job_to_response(job)


@app.get("/train", response_model=List[TrainJobResponse])
async def list_jobs():
    """Return a summary of all training jobs."""
    with _jobs_lock:
        return [_job_to_response(j) for j in _train_jobs.values()]


@app.get("/train/{job_id}", response_model=TrainJobResponse)
async def get_job(job_id: str):
    """Return the current status and progress for one training job."""
    job = _get_job_or_404(job_id)
    return _job_to_response(job)


@app.get("/train/{job_id}/model")
async def download_model(job_id: str):
    """Download the trained ``.pt`` checkpoint.

    Only available once the job status is ``completed``.
    """
    job = _get_job_or_404(job_id)
    if job.status != "completed":
        raise HTTPException(
            status_code=409,
            detail=f"Job is '{job.status}', not 'completed'.",
        )
    return FileResponse(
        path=str(job.checkpoint_path),
        media_type="application/octet-stream",
        filename=job.checkpoint_path.name,
    )


@app.post("/train/{job_id}/load")
async def load_trained_model(job_id: str):
    """Load a completed training job's checkpoint into the inference engine.

    After this call ``POST /predict`` will use the newly trained model.
    """
    job = _get_job_or_404(job_id)
    if job.status != "completed":
        raise HTTPException(
            status_code=409,
            detail=f"Job is '{job.status}', not 'completed'.",
        )
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(
        _infer_executor, _load_model, str(job.checkpoint_path), _device
    )
    return {"message": f"Model from job {job_id} loaded for inference."}


@app.delete("/train/{job_id}", status_code=204)
async def delete_job(job_id: str):
    """Delete a training job and remove all its temporary files.

    Running jobs are not forcibly killed, but the record and files are removed
    once the background thread finishes or as soon as the request is handled.
    """
    job = _get_job_or_404(job_id)
    with _jobs_lock:
        del _train_jobs[job_id]
    shutil.rmtree(job.work_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Training route helpers
# ---------------------------------------------------------------------------

def _get_job_or_404(job_id: str) -> _TrainJob:
    job = _train_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


def _job_to_response(job: _TrainJob) -> TrainJobResponse:
    return TrainJobResponse(
        job_id=job.job_id,
        status=job.status,
        progress=job.progress,
        checkpoint_path=str(job.checkpoint_path) if job.checkpoint_path else None,
        error=job.error,
        created_at=job.created_at,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Console-script entry point: ``inr-api-server``."""
    parser = argparse.ArgumentParser(
        description="Start the Image INR inference + training API server.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("MODEL_PATH"),
        metavar="PATH",
        help="Path to a model checkpoint (.pt) to pre-load for inference. "
             "Can also be set via MODEL_PATH env var. Omit to start without "
             "a pre-loaded model (use POST /train then POST /train/{id}/load).",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--device", default=None,
        help="PyTorch device (e.g. 'cuda', 'cpu'). Auto-detected when omitted."
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="Thread-pool size for parallel chunk inference."
    )
    args = parser.parse_args()

    _infer_executor._max_workers = args.workers

    if args.model:
        _load_model(args.model, args.device)
    else:
        _device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[api_server] No model pre-loaded. Device: {_device}")
        print("[api_server] Use POST /train to train and POST /train/{id}/load to activate.")

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
