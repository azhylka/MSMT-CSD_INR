#!/usr/bin/env python3
"""FastAPI inference server for a trained Image INR model.

Loads a checkpoint produced by ``train_image.py`` and exposes an HTTP API
that evaluates the model at caller-supplied coordinates.  Multiple coordinates
are processed together as a single batched forward pass (GPU) or in parallel
chunks (CPU), so throughput scales naturally with hardware.

Usage
-----
# Start the server (GPU auto-detected)
python api_server.py --model output/model.pt

# Explicit device / port
python api_server.py --model output/model.pt --device cpu --port 8080

# Using uvicorn directly (for production)
MODEL_PATH=output/model.pt uvicorn api_server:app --host 0.0.0.0 --port 8000

API endpoints
-------------
POST /predict
    Body  : {"coordinates": [[x1, y1], [x2, y2], ...]}
    Reply : {"predictions": [[v1, ...], [v2, ...], ...], "shape": [N, C]}

POST /predict/chunked
    Same as /predict but splits coordinates into chunks and processes them
    in parallel threads — useful for very large coordinate sets on CPU.

GET  /model_info
    Returns model configuration, expected coordinate dimensionality, etc.

GET  /health
    Liveness probe.
"""

import argparse
import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator

from image_inr_model import ImageINR

# ---------------------------------------------------------------------------
# Global state (populated at startup)
# ---------------------------------------------------------------------------

_model: ImageINR = None
_device: str = None
_checkpoint_meta: dict = {}
_executor: ThreadPoolExecutor = None

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Image INR API",
    description="Query a trained Implicit Neural Representation at arbitrary coordinates.",
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Pydantic schemas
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


class ModelInfoResponse(BaseModel):
    in_dim: int
    out_channels: int
    image_shape: List[int]
    ndim: int
    source_image: str
    device: str
    model_config_: dict  # renamed to avoid clash with Pydantic v2 reserved name


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def _infer_batch(coords_tensor: torch.Tensor) -> torch.Tensor:
    """Run a forward pass on an already-prepared coordinate tensor."""
    with torch.no_grad():
        return _model(coords_tensor.to(_device)).cpu()


def _infer_coords(coords: List[List[float]]) -> torch.Tensor:
    """Convert coordinate list to tensor and run inference."""
    t = torch.tensor(coords, dtype=torch.float32)
    return _infer_batch(t)


def _infer_chunked(
    coords: List[List[float]],
    chunk_size: int,
) -> torch.Tensor:
    """Split *coords* into chunks, process each chunk in a thread-pool, and
    concatenate the results.

    On GPU this offers little benefit over a single batch (CUDA is already
    parallel), but on CPU it allows different chunks to run on separate cores
    via PyTorch's internal threading *and* the OS thread scheduler.
    """
    tensor = torch.tensor(coords, dtype=torch.float32)
    chunks = tensor.split(chunk_size)

    futures = [
        _executor.submit(_infer_batch, chunk)
        for chunk in chunks
    ]
    results = [f.result() for f in futures]
    return torch.cat(results, dim=0)


# ---------------------------------------------------------------------------
# Startup / shutdown
# ---------------------------------------------------------------------------

def _load_model(checkpoint_path: str, device: str | None) -> None:
    global _model, _device, _checkpoint_meta

    _device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=_device, weights_only=False)

    _checkpoint_meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}

    _model = ImageINR(**ckpt["model_config"]).to(_device)
    _model.load_state_dict(ckpt["model_state_dict"])
    _model.eval()

    print(f"[api_server] Model loaded on {_device}")
    print(f"[api_server] in_dim={ckpt['model_config']['in_dim']}, "
          f"out_channels={ckpt['model_config']['out_channels']}")


# ---------------------------------------------------------------------------
# Routes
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
    return ModelInfoResponse(
        in_dim=meta["model_config"]["in_dim"],
        out_channels=meta["model_config"]["out_channels"],
        image_shape=meta.get("image_shape", []),
        ndim=meta.get("ndim", meta["model_config"]["in_dim"]),
        source_image=meta.get("source_image", ""),
        device=_device,
        model_config_=meta["model_config"],
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """Evaluate the model at all provided coordinates in a single batch.

    Coordinates must be normalized to [-1, 1] along each spatial axis.
    The number of values per coordinate must match the model's ``in_dim``
    (2 for a 2-D image, 3 for a 3-D volume).
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    expected_dim = _checkpoint_meta["model_config"]["in_dim"]
    for i, coord in enumerate(request.coordinates):
        if len(coord) != expected_dim:
            raise HTTPException(
                status_code=422,
                detail=f"Coordinate {i} has {len(coord)} element(s); "
                       f"model expects {expected_dim}.",
            )

    loop = asyncio.get_event_loop()
    result: torch.Tensor = await loop.run_in_executor(
        _executor, _infer_coords, request.coordinates
    )

    return PredictResponse(
        predictions=result.tolist(),
        shape=list(result.shape),
    )


@app.post("/predict/chunked", response_model=PredictResponse)
async def predict_chunked(request: PredictRequest, chunk_size: int = 1024):
    """Evaluate the model at all provided coordinates using parallel chunks.

    The coordinate list is split into chunks of *chunk_size* and processed
    concurrently in the server's thread pool.  This can improve throughput
    for large requests on multi-core CPU machines.

    Parameters
    ----------
    chunk_size : int
        Number of coordinates per chunk (query parameter, default 1024).
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    expected_dim = _checkpoint_meta["model_config"]["in_dim"]
    for i, coord in enumerate(request.coordinates):
        if len(coord) != expected_dim:
            raise HTTPException(
                status_code=422,
                detail=f"Coordinate {i} has {len(coord)} element(s); "
                       f"model expects {expected_dim}.",
            )

    loop = asyncio.get_event_loop()
    result: torch.Tensor = await loop.run_in_executor(
        _executor,
        _infer_chunked,
        request.coordinates,
        chunk_size,
    )

    return PredictResponse(
        predictions=result.tolist(),
        shape=list(result.shape),
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Start the Image INR inference API server.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("MODEL_PATH", "output/model.pt"),
        metavar="PATH",
        help="Path to the model checkpoint (.pt) produced by train_image.py. "
             "Can also be set via the MODEL_PATH environment variable.",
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

    _executor = ThreadPoolExecutor(max_workers=args.workers)
    _load_model(args.model, args.device)

    uvicorn.run(app, host=args.host, port=args.port)
