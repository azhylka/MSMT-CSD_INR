"""INR-based PMF generator and direction getter for dipy tractography.

Three levels of integration with dipy's tracking pipeline:

INRPmfGen
    Evaluates the INR at arbitrary voxel positions and returns a probability
    mass function over sphere vertices.  Works in pure Python so it cannot
    be used inside dipy's Cython tracking loop (which calls get_pmf_c at the
    C level with the GIL released).  Use it for custom Python tracking loops
    or for analysis / debugging.

INRDirectionGetter
    Factory that evaluates the INR on the full spatial grid once, producing a
    smooth SH array, then wraps it in dipy's ProbabilisticDirectionGetter via
    from_shcoeff().  This IS compatible with LocalTracking and all other dipy
    direction getters because the Cython SHCoeffPmfGen reads the pre-computed
    grid by trilinear interpolation — the only difference from standard CSD
    tracking is that the SH coefficients come from the INR (continuous,
    smooth representation) rather than the raw discrete voxel array.

evaluate_on_grid / load_checkpoint / train_inr_on_fod
    Low-level utilities used by both classes and by run_tractography.py.
"""

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from .image_inr_model import ImageINR


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint I/O
# ─────────────────────────────────────────────────────────────────────────────


def load_checkpoint(
    ckpt_path: "str | Path",
    device: Optional[str] = None,
) -> "tuple[ImageINR, dict, str]":
    """Load a trained INR checkpoint.

    Returns
    -------
    model  : ImageINR  (eval mode, on *device*)
    ckpt   : full checkpoint dict
    device : resolved device string
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model = ImageINR(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt, device


# ─────────────────────────────────────────────────────────────────────────────
# Grid evaluation
# ─────────────────────────────────────────────────────────────────────────────


def evaluate_on_grid(
    model: "ImageINR",
    spatial_shape: "tuple[int, int, int]",
    device: str,
    batch_size: int = 8192,
    verbose: bool = True,
) -> np.ndarray:
    """Evaluate the INR at every voxel centre of the spatial grid.

    Coordinates are normalised to [-1, 1]^3 per axis, matching the
    convention used during training (image_dataset.py linspace(-1, 1, S)).

    Parameters
    ----------
    model : ImageINR  (eval mode, on *device*)
    spatial_shape : (X, Y, Z)
    device : torch device string
    batch_size : voxels per GPU batch
    verbose : show tqdm progress bar

    Returns
    -------
    sh_array : float64 ndarray, shape (X, Y, Z, n_channels)
        SH coefficients ready for dipy's SHCoeffPmfGen / from_shcoeff().
        float64 because dipy's Cython typed-memoryview expects double.
    """
    X, Y, Z = spatial_shape
    coords = torch.stack(
        torch.meshgrid(
            torch.linspace(-1.0, 1.0, X),
            torch.linspace(-1.0, 1.0, Y),
            torch.linspace(-1.0, 1.0, Z),
            indexing="ij",
        ),
        dim=-1,
    ).reshape(-1, 3)  # (X*Y*Z, 3)

    parts = []
    with torch.no_grad():
        for start in tqdm(
            range(0, len(coords), batch_size),
            desc="  INR grid eval",
            disable=not verbose,
            unit="batch",
        ):
            parts.append(model(coords[start : start + batch_size].to(device)).cpu())

    return torch.cat(parts).numpy().reshape(X, Y, Z, -1).astype(np.float64)


# ─────────────────────────────────────────────────────────────────────────────
# INRPmfGen — per-query INR evaluation (custom Python tracking loops)
# ─────────────────────────────────────────────────────────────────────────────


class INRPmfGen:
    """PMF generator backed by a live INR model.

    Evaluates the neural network at arbitrary sub-voxel positions and
    converts SH coefficients to a probability mass function over sphere
    vertices on the fly.

    Limitations
    -----------
    This class **cannot** be used as a drop-in for dipy's Cython PmfGen
    because the tracking loop calls get_pmf_c() at the C level (nogil),
    which cannot be overridden from Python.  Use it in a custom Python
    tracking loop, or for analysis / per-point queries.

    For standard LocalTracking compatibility use INRDirectionGetter instead.

    Parameters
    ----------
    model : ImageINR  (eval mode)
    ckpt_meta : checkpoint dict (contains image_shape)
    sphere : dipy Sphere
    sh_order : int  (max SH order, inferred from n_coeffs if omitted)
    basis_type : 'tournier07' or 'descoteaux07'
    legacy : bool  (passed to the SH basis function)
    device : torch device string  (auto-detected when None)
    """

    def __init__(
        self,
        model: "ImageINR",
        ckpt_meta: dict,
        sphere,
        sh_order: Optional[int] = None,
        basis_type: str = "tournier07",
        legacy: bool = True,
        device: Optional[str] = None,
    ):
        from dipy.reconst.shm import order_from_ncoef, sph_harm_lookup

        self.model = model
        self.sphere = sphere
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.spatial_shape = np.array(ckpt_meta["image_shape"][:3], dtype=np.float64)

        n_coeffs = ckpt_meta["model_config"]["out_channels"]
        if sh_order is None:
            sh_order = order_from_ncoef(n_coeffs)

        basis_fn = sph_harm_lookup.get(basis_type)
        if basis_fn is None:
            raise ValueError(
                f"Unknown basis_type '{basis_type}'. "
                f"Valid: {list(sph_harm_lookup.keys())}"
            )
        # B : (n_verts, n_coeffs)  — same matrix as dipy's SHCoeffPmfGen
        self.B, _, _ = basis_fn(sh_order, sphere.theta, sphere.phi, legacy=legacy)
        self.B = self.B.astype(np.float64)

    # ── coordinate helpers ────────────────────────────────────────────────────

    def _to_norm(self, points_vox: np.ndarray) -> torch.Tensor:
        """Voxel-space coords → normalised [-1, 1]^3 tensor."""
        norm = 2.0 * np.asarray(points_vox, dtype=np.float32) / (
            self.spatial_shape.astype(np.float32) - 1
        ) - 1.0
        return torch.tensor(norm, dtype=torch.float32, device=self.device)

    # ── public API ────────────────────────────────────────────────────────────

    def get_pmf(self, point_vox) -> np.ndarray:
        """PMF at a single voxel-space point.

        Parameters
        ----------
        point_vox : array-like, shape (3,)
            Position in voxel coordinates (float, sub-voxel positions allowed).

        Returns
        -------
        pmf : float64 ndarray, shape (n_sphere_vertices,)
        """
        t = self._to_norm(np.asarray(point_vox, dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            sh = self.model(t).cpu().numpy()[0]  # (n_coeffs,)
        pmf = self.B @ sh
        np.clip(pmf, 0, None, out=pmf)
        return pmf

    def get_pmf_batch(self, points_vox: np.ndarray) -> np.ndarray:
        """PMF at multiple voxel-space points.

        Parameters
        ----------
        points_vox : ndarray, shape (N, 3)

        Returns
        -------
        pmf : float64 ndarray, shape (N, n_sphere_vertices)
        """
        t = self._to_norm(points_vox)
        with torch.no_grad():
            sh = self.model(t).cpu().numpy()  # (N, n_coeffs)
        pmf = sh @ self.B.T  # (N, n_verts)
        np.clip(pmf, 0, None, out=pmf)
        return pmf


# ─────────────────────────────────────────────────────────────────────────────
# INRDirectionGetter — factory for dipy-compatible direction getters
# ─────────────────────────────────────────────────────────────────────────────


class INRDirectionGetter:
    """Factory that creates dipy ProbabilisticDirectionGetters backed by an INR.

    The INR is evaluated on the full spatial grid once to produce a smooth SH
    array.  The resulting array is passed to
    ProbabilisticDirectionGetter.from_shcoeff(), giving a direction getter
    that is fully compatible with LocalTracking and all other dipy tracking
    utilities.

    Examples
    --------
    >>> dg = INRDirectionGetter.from_checkpoint(
    ...     "model.pt", max_angle=30, sphere=sphere
    ... )
    >>> streamlines = LocalTracking(dg, stopping_criterion, seeds, affine, 0.5)

    >>> # Or from a pre-computed SH array:
    >>> sh = evaluate_on_grid(model, (224, 224, 132), "cuda")
    >>> dg = INRDirectionGetter.from_sh_array(sh, max_angle=30, sphere=sphere)
    """

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: "str | Path",
        max_angle: float,
        sphere,
        basis_type: str = "tournier07",
        legacy: bool = True,
        pmf_threshold: float = 0.1,
        device: Optional[str] = None,
        batch_size: int = 8192,
        verbose: bool = True,
    ):
        """Load INR, evaluate on grid, return ProbabilisticDirectionGetter.

        Parameters
        ----------
        ckpt_path : path to a .pt checkpoint produced by train_image.py
        max_angle : maximum turning angle in degrees
        sphere : dipy Sphere used for discrete PMF sampling
        basis_type : SH basis convention matching the FOD data.
            'tournier07' for MRtrix3 output, 'descoteaux07' for dipy output.
        legacy : whether to use the legacy SH normalisation (True matches
            pre-3.0.3 MRtrix3 and pre-1.3 dipy)
        pmf_threshold : directions with PMF below this are discarded
        device : torch device (auto-detected when None)
        batch_size : INR queries per GPU batch during grid evaluation
        verbose : show tqdm progress bar

        Returns
        -------
        ProbabilisticDirectionGetter
        """
        model, ckpt, dev = load_checkpoint(ckpt_path, device)
        spatial_shape = tuple(ckpt["image_shape"][:3])

        sh_array = evaluate_on_grid(model, spatial_shape, dev,
                                    batch_size=batch_size, verbose=verbose)
        del model
        if "cuda" in dev:
            torch.cuda.empty_cache()

        return cls.from_sh_array(
            sh_array, max_angle, sphere,
            basis_type=basis_type,
            legacy=legacy,
            pmf_threshold=pmf_threshold,
        )

    @classmethod
    def from_sh_array(
        cls,
        sh_array: np.ndarray,
        max_angle: float,
        sphere,
        basis_type: str = "tournier07",
        legacy: bool = True,
        pmf_threshold: float = 0.1,
    ):
        """Create direction getter from a pre-computed INR SH grid.

        Parameters
        ----------
        sh_array : float64 ndarray, shape (X, Y, Z, n_coeffs)
            SH coefficients from evaluate_on_grid().
        max_angle : maximum turning angle in degrees
        sphere : dipy Sphere
        basis_type, legacy, pmf_threshold : see from_checkpoint()

        Returns
        -------
        ProbabilisticDirectionGetter
        """
        from dipy.direction import ProbabilisticDirectionGetter

        return ProbabilisticDirectionGetter.from_shcoeff(
            sh_array,
            max_angle=max_angle,
            sphere=sphere,
            basis_type=basis_type,
            legacy=legacy,
            pmf_threshold=pmf_threshold,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Training helper
# ─────────────────────────────────────────────────────────────────────────────


def train_inr_on_fod(
    fod_path: "str | Path",
    output_dir: "str | Path",
    checkpoint_name: str = "inr_model.pt",
    epochs: int = 200,
    lr: float = 1e-3,
    batch_size: int = 8192,
    hidden_dim: int = 256,
    n_layers: int = 4,
    lpos: int = 256,
    sigma: float = 10.0,
    device: Optional[str] = None,
) -> Path:
    """Train an INR on a 4-D FOD NIfTI volume.

    4-D NIfTI auto-detection disables value normalisation and sets
    linear_output=True, which is required for SH coefficients (can be negative).

    Returns the checkpoint Path.
    """
    from train_image import TrainConfig, train as _train_inr

    cfg = TrainConfig(
        image=str(fod_path),
        output=str(output_dir),
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        lpos=lpos,
        sigma=sigma,
        checkpoint_name=checkpoint_name,
        device=device,
    )
    return _train_inr(cfg)
