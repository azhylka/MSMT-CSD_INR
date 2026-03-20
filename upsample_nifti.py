#!/usr/bin/env python3
"""Upsample a NIfTI image by querying a trained INR model via the API.

The model was fitted to coordinates in the same [-1, 1] space as
``image_dataset.py`` uses.  This script creates a new, finer coordinate
grid that spans the same physical field-of-view, queries the API in
chunks, and writes the result as a NIfTI volume with an updated affine.

The target resolution must be specified with exactly one of:
  --voxel-size MM [MM [MM]]   — desired output voxel size (isotropic or per-axis)
  --matrix-size N [N [N]]     — desired output matrix dimensions (per-axis)

Both options accept either a single value (applied to all spatial axes)
or one value per spatial axis (X Y Z).

Examples
--------
# Halve the voxel size (2× isotropic upsampling)
python upsample_nifti.py --input brain.nii.gz --output brain_2x.nii.gz \\
    --voxel-size 0.5

# Anisotropic voxel size
python upsample_nifti.py --input brain.nii.gz --output brain_hires.nii.gz \\
    --voxel-size 0.8 0.8 1.2

# Explicit matrix dimensions
python upsample_nifti.py --input fod.nii.gz --output fod_hires.nii.gz \\
    --matrix-size 288 346 288

# Custom API URL, larger HTTP chunks, recover original physical units
python upsample_nifti.py --input fod.nii.gz --output fod_hires.nii.gz \\
    --matrix-size 288 346 288 --api http://gpu-node:8000 \\
    --chunk-size 8192 --invert-normalization
"""

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import requests


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _broadcast(values: list, ndim: int, name: str) -> np.ndarray:
    """Expand a length-1 list to *ndim* or validate a length-*ndim* list."""
    if len(values) == 1:
        return np.array(values * ndim)
    if len(values) == ndim:
        return np.array(values)
    sys.exit(
        f"Error: --{name} expects 1 or {ndim} values, got {len(values)}."
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Upsample a NIfTI image via a trained INR API.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input", required=True, metavar="PATH",
                   help="Path to the source NIfTI file (.nii or .nii.gz).")
    p.add_argument("--output", required=True, metavar="PATH",
                   help="Path for the upsampled output NIfTI file.")
    p.add_argument("--api", default="http://localhost:8000", metavar="URL",
                   help="Base URL of the running api_server.py instance.")

    # Mutually exclusive target-resolution options
    size_grp = p.add_mutually_exclusive_group(required=True)
    size_grp.add_argument(
        "--voxel-size", nargs="+", type=float, metavar="MM",
        help="Target voxel size in mm.  Supply one value (isotropic) or three "
             "values (X Y Z).",
    )
    size_grp.add_argument(
        "--matrix-size", nargs="+", type=int, metavar="N",
        help="Target matrix dimensions.  Supply one value (all axes equal) or "
             "three values (X Y Z).",
    )

    p.add_argument(
        "--chunk-size", type=int, default=4096, metavar="N",
        help="Number of coordinates sent per HTTP request.  Reduce if you hit "
             "request-size limits; increase for better throughput.",
    )
    p.add_argument(
        "--invert-normalization", action="store_true",
        help="Ask the server to invert the training-time normalization, "
             "returning values in the original physical units.  Use when the "
             "model was trained with --normalize (intensity volumes).",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Coordinate helpers
# ---------------------------------------------------------------------------

def _make_coords(shape: tuple) -> np.ndarray:
    """Normalized [-1, 1] coordinate grid matching image_dataset.py convention.

    Returns an (N, ndim) float32 array where N = prod(shape).
    """
    axes = [np.linspace(-1.0, 1.0, s, dtype=np.float32) for s in shape]
    grids = np.meshgrid(*axes, indexing="ij")
    return np.stack(grids, axis=-1).reshape(-1, len(shape))


# ---------------------------------------------------------------------------
# Shape / affine calculations
# ---------------------------------------------------------------------------

def _old_voxel_sizes(affine: np.ndarray) -> np.ndarray:
    """Extract per-axis voxel sizes (mm) from a NIfTI affine."""
    return np.sqrt((affine[:3, :3] ** 2).sum(axis=0))


def new_shape_from_voxel_size(
    old_shape: np.ndarray,
    old_voxel_size: np.ndarray,
    new_voxel_size: np.ndarray,
) -> np.ndarray:
    """Matrix size that covers the same FOV at the requested voxel size.

    FOV is defined as the distance between the centres of the first and last
    voxels: FOV = (n - 1) × voxel_size.  The new matrix size is therefore:
        new_n = round(FOV / new_voxel_size) + 1
    """
    fov = (old_shape - 1) * old_voxel_size
    return np.round(fov / new_voxel_size).astype(int) + 1


def updated_affine(
    old_affine: np.ndarray,
    old_shape: np.ndarray,
    new_shape: np.ndarray,
) -> np.ndarray:
    """Affine for the upsampled grid that preserves the physical FOV.

    Scales each column of the rotation/voxel-size block by the ratio
    (old_n - 1) / (new_n - 1) while keeping the origin unchanged.
    The resulting affine maps new voxel indices to the same world
    coordinates as the old affine does for the old indices.
    """
    safe_new = np.where(new_shape > 1, new_shape, 2)   # avoid divide-by-zero
    safe_old = np.where(old_shape > 1, old_shape, 2)
    scale = (safe_old - 1) / (safe_new - 1)
    new_affine = old_affine @ np.diag([*scale, 1.0])
    return new_affine


# ---------------------------------------------------------------------------
# API queries
# ---------------------------------------------------------------------------

def _check_api(api_url: str) -> None:
    try:
        r = requests.get(f"{api_url}/health", timeout=5)
        r.raise_for_status()
        info = r.json()
    except Exception as exc:
        sys.exit(f"Error: cannot reach API at {api_url} — {exc}")
    if not info.get("model_loaded"):
        sys.exit("Error: API server is running but no model is loaded.")


def _model_in_dim(api_url: str) -> int:
    r = requests.get(f"{api_url}/model_info", timeout=5)
    r.raise_for_status()
    return r.json()["in_dim"]


def query_api(
    coords: np.ndarray,
    api_url: str,
    chunk_size: int,
    invert_normalization: bool,
) -> np.ndarray:
    """Send *coords* to the API in HTTP chunks and concatenate the results.

    Parameters
    ----------
    coords : (N, D) float32 array of normalized coordinates.

    Returns
    -------
    (N, C) float32 array of model predictions.
    """
    suffix = "?invert_normalization=true" if invert_normalization else ""
    endpoint = f"{api_url}/predict{suffix}"

    n_total = len(coords)
    all_preds: list[list[float]] = []

    for start in range(0, n_total, chunk_size):
        batch = coords[start : start + chunk_size].tolist()
        resp = requests.post(endpoint, json={"coordinates": batch}, timeout=60)
        try:
            resp.raise_for_status()
        except requests.HTTPError as exc:
            sys.exit(f"API error: {exc}\n{resp.text}")

        all_preds.extend(resp.json()["predictions"])

        done = min(start + chunk_size, n_total)
        pct = done / n_total * 100
        print(f"  {done:>{len(str(n_total))}}/{n_total}  ({pct:.1f}%)", end="\r")

    print()  # newline after progress
    return np.array(all_preds, dtype=np.float32)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # ------------------------------------------------------------------
    # Load source image
    # ------------------------------------------------------------------
    print(f"Loading  : {args.input}")
    src_img = nib.load(args.input)
    src_data = src_img.get_fdata(dtype=np.float32)
    src_affine = src_img.affine
    src_shape = np.array(src_data.shape[:3], dtype=int)
    old_voxel_size = _old_voxel_sizes(src_affine)

    is_4d = src_data.ndim == 4
    n_channels = src_data.shape[3] if is_4d else 1

    print(f"  Shape  : {tuple(src_shape)}  ({'4-D' if is_4d else '3-D'},"
          f" {n_channels} channel(s))")
    print(f"  Voxels : {old_voxel_size[0]:.4g} × {old_voxel_size[1]:.4g} × "
          f"{old_voxel_size[2]:.4g} mm")

    # ------------------------------------------------------------------
    # Resolve target shape
    # ------------------------------------------------------------------
    if args.voxel_size is not None:
        new_voxel_size = _broadcast(args.voxel_size, 3, "voxel-size")
        new_shape = new_shape_from_voxel_size(src_shape, old_voxel_size, new_voxel_size)
    else:
        new_shape = _broadcast(args.matrix_size, 3, "matrix-size")
        # Derive the implied voxel size (for display only)
        safe = np.where(new_shape > 1, new_shape, 2)
        safe_old = np.where(src_shape > 1, src_shape, 2)
        new_voxel_size = old_voxel_size * (safe_old - 1) / (safe - 1)

    print(f"\nTarget")
    print(f"  Shape  : {tuple(new_shape)}")
    print(f"  Voxels : {new_voxel_size[0]:.4g} × {new_voxel_size[1]:.4g} × "
          f"{new_voxel_size[2]:.4g} mm")
    print(f"  Voxels : {new_shape.prod():,} total")

    # ------------------------------------------------------------------
    # Validate against API model
    # ------------------------------------------------------------------
    print(f"\nAPI      : {args.api}")
    _check_api(args.api)
    in_dim = _model_in_dim(args.api)
    if in_dim != 3:
        sys.exit(
            f"Error: model expects {in_dim}-D coordinates but NIfTI is 3-D spatial. "
            "Make sure the correct model is loaded."
        )

    # ------------------------------------------------------------------
    # Build coordinate grid and query
    # ------------------------------------------------------------------
    print(f"\nQuerying API (chunk_size={args.chunk_size}) …")
    coords = _make_coords(tuple(new_shape))      # (N, 3)
    preds = query_api(coords, args.api, args.chunk_size, args.invert_normalization)
    # preds shape: (N, C)

    # ------------------------------------------------------------------
    # Reconstruct volume
    # ------------------------------------------------------------------
    if n_channels == 1:
        volume = preds.reshape(*new_shape)
    else:
        volume = preds.reshape(*new_shape, n_channels)

    # ------------------------------------------------------------------
    # Update affine and save
    # ------------------------------------------------------------------
    new_affine = updated_affine(src_affine, src_shape, new_shape)

    out_img = nib.Nifti1Image(volume, affine=new_affine, header=src_img.header)
    out_img.header.set_data_shape(volume.shape)
    out_img.header.set_zooms(
        (*new_voxel_size, *src_img.header.get_zooms()[3:])
        if is_4d else new_voxel_size
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(out_img, out_path)
    print(f"\nSaved    : {out_path}")
    print(f"  Shape  : {volume.shape}")
    print(f"  Voxels : {new_voxel_size[0]:.4g} × {new_voxel_size[1]:.4g} × "
          f"{new_voxel_size[2]:.4g} mm")


if __name__ == "__main__":
    main()
