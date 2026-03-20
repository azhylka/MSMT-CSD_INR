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

    Add ?invert_normalization=true to get values in the original physical
    range (e.g. raw SH coefficient magnitudes when the model was trained
    without normalization, or original intensity units for normalized volumes).

POST /predict/chunked
    Same as /predict but splits coordinates into chunks and processes them
    in parallel threads — useful for very large coordinate sets on CPU.

GET  /model_info
    Returns model configuration, coordinate dimensionality, normalization
    stats, and whether raw or normalized values are returned by default.

GET  /health
    Liveness probe.
"""

import argparse
import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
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
    # Tells the caller whether inverse normalization was applied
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

    futures = [_executor.submit(_infer_batch, chunk) for chunk in chunks]
    results = [f.result() for f in futures]
    return torch.cat(results, dim=0)


def _apply_inverse_norm(result: torch.Tensor) -> torch.Tensor:
    """Convert model output from training space back to original physical units.

    original_value = prediction * value_scale + value_offset

    For models trained without normalization (e.g. SH/FOD volumes) scale=1
    and offset=0, so this is a no-op.
    """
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
# Startup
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
async def predict(
    request: PredictRequest,
    invert_normalization: bool = False,
):
    """Evaluate the model at all provided coordinates in a single batch.

    Coordinates must be normalized to [-1, 1] along each spatial axis.
    The number of values per coordinate must match the model's ``in_dim``
    (2 for a 2-D image, 3 for a 3-D or 4-D volume such as FOD/SH).

    Parameters
    ----------
    invert_normalization : bool
        When True the predictions are converted back to the original physical
        units using the scale/offset stored in the checkpoint.  Has no effect
        when the model was trained without normalization (scale=1, offset=0).
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    _validate_coords(request.coordinates)

    loop = asyncio.get_event_loop()
    result: torch.Tensor = await loop.run_in_executor(
        _executor, _infer_coords, request.coordinates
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
    """Evaluate the model at all provided coordinates using parallel chunks.

    The coordinate list is split into chunks of *chunk_size* and processed
    concurrently in the server's thread pool.  This can improve throughput
    for large requests on multi-core CPU machines.

    Parameters
    ----------
    chunk_size : int
        Number of coordinates per chunk (query parameter, default 1024).
    invert_normalization : bool
        See /predict.
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    _validate_coords(request.coordinates)

    loop = asyncio.get_event_loop()
    result: torch.Tensor = await loop.run_in_executor(
        _executor,
        _infer_chunked,
        request.coordinates,
        chunk_size,
    )

    if invert_normalization:
        result = _apply_inverse_norm(result)

    return PredictResponse(
        predictions=result.tolist(),
        shape=list(result.shape),
        inverted=invert_normalization,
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
