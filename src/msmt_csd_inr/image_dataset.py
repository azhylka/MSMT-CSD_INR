from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def _make_coords(shape: tuple) -> torch.Tensor:
    """Return normalized [-1, 1] coordinate grid for the given shape.

    Returns a tensor of shape (*shape, len(shape)).
    """
    axes = [torch.linspace(-1.0, 1.0, s) for s in shape]
    grids = torch.meshgrid(*axes, indexing="ij")
    return torch.stack(grids, dim=-1)


class ImageDataset(Dataset):
    """Dataset for 2-D images or 3-D/4-D NIfTI volumes used to train an INR.

    Each sample is a pair (coordinate, value) where coordinates are
    normalized to [-1, 1] along every spatial axis.

    Value normalization
    -------------------
    normalize=True  (default for 2-D images and 3-D NIfTI)
        Values are shifted/scaled to [0, 1].  The offset and scale are stored
        in ``self.value_offset`` and ``self.value_scale`` so predictions can be
        inverted to the original physical range.

    normalize=False  (default for 4-D NIfTI, e.g. FOD/SH volumes)
        Values are kept in their original physical units (SH coefficients can
        be negative; normalising them would destroy sign information).
        ``value_offset=0`` and ``value_scale=1`` in this case.

    normalize=None  (auto-detect, the default when not supplied)
        4-D NIfTI  →  normalize=False
        Everything else  →  normalize=True

    Supported input formats
    -----------------------
    2-D : PNG / JPG / TIFF / BMP  (via Pillow)
    3-D : NIfTI (.nii / .nii.gz) — scalar intensity volume
    4-D : NIfTI (.nii / .nii.gz) — multi-channel volume, e.g. SH coefficients
          representing fiber orientation distributions (FODs)
    """

    def __init__(
        self,
        image_path: str | Path,
        normalize: bool | None = None,
    ) -> None:
        path = Path(image_path)
        suffix = "".join(path.suffixes).lower()
        self._normalize_override = normalize  # None → auto

        if suffix in (".nii", ".nii.gz"):
            self._load_nifti(path)
        else:
            self._load_2d(path)

    # ------------------------------------------------------------------
    # Loaders
    # ------------------------------------------------------------------

    def _load_2d(self, path: Path) -> None:
        from PIL import Image

        img = Image.open(path)
        arr = np.array(img, dtype=np.float32)

        if arr.ndim == 2:
            arr = arr[:, :, None]  # (H, W, 1)

        # 2-D pixel images: always normalize to [0, 1]
        normalize = True if self._normalize_override is None else self._normalize_override
        if normalize:
            self.value_offset = float(arr.min())
            self.value_scale = max(float(arr.max()) - self.value_offset, 1e-8)
            arr = (arr - self.value_offset) / self.value_scale
        else:
            self.value_offset = 0.0
            self.value_scale = 1.0

        self.normalized = normalize
        self.ndim = 2
        self.shape = arr.shape[:2]           # (H, W)
        self.n_channels = arr.shape[2]

        coords = _make_coords(self.shape)    # (H, W, 2)
        self.coords = coords.reshape(-1, 2)
        self.values = torch.tensor(arr.reshape(-1, self.n_channels))

    def _load_nifti(self, path: Path) -> None:
        import nibabel as nib

        img = nib.as_closest_canonical(nib.load(path))
        data = img.get_fdata(dtype=np.float32)

        if data.ndim not in (3, 4):
            raise ValueError(f"Unsupported NIfTI dimensionality: {data.ndim}")

        is_4d = data.ndim == 4

        # Auto-detect normalization: 4-D volumes (e.g. SH / FOD) keep raw values
        if self._normalize_override is None:
            normalize = not is_4d
        else:
            normalize = self._normalize_override

        if normalize:
            lo = float(data.min())
            hi = float(data.max())
            self.value_offset = lo
            self.value_scale = max(hi - lo, 1e-8)
            data = (data - lo) / self.value_scale
        else:
            self.value_offset = 0.0
            self.value_scale = 1.0

        self.normalized = normalize
        self.ndim = 3

        if is_4d:
            self.shape = data.shape[:3]
            self.n_channels = data.shape[3]
        else:
            self.shape = data.shape
            self.n_channels = 1
            data = data[..., None]  # (X, Y, Z, 1) for uniform handling

        coords = _make_coords(self.shape)   # (*shape, 3)
        self.coords = coords.reshape(-1, 3)
        self.values = torch.tensor(data.reshape(-1, self.n_channels))

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.coords)

    def __getitem__(self, idx: int):
        return self.coords[idx], self.values[idx]

    @property
    def in_dim(self) -> int:
        return self.ndim
