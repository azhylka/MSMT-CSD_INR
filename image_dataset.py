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
    """Dataset for 2-D images or 3-D NIfTI volumes used to train an INR.

    Each sample is a pair (coordinate, pixel_value) where:
    - coordinate is normalized to [-1, 1] along every spatial axis
    - pixel_value is normalized to [0, 1]

    Supported formats
    -----------------
    2-D : PNG / JPG / TIFF / BMP  (via Pillow)
    3-D : NIfTI  (.nii or .nii.gz, via nibabel)
    """

    def __init__(self, image_path: str | Path) -> None:
        path = Path(image_path)
        suffix = "".join(path.suffixes).lower()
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

        arr /= 255.0  # normalise to [0, 1]

        self.ndim = 2
        self.shape = arr.shape[:2]          # (H, W)
        self.n_channels = arr.shape[2]

        coords = _make_coords(self.shape)   # (H, W, 2)
        self.coords = coords.reshape(-1, 2)
        self.values = torch.tensor(arr.reshape(-1, self.n_channels))

    def _load_nifti(self, path: Path) -> None:
        import nibabel as nib

        img = nib.load(path)
        data = img.get_fdata(dtype=np.float32)

        # Normalise to [0, 1]
        lo, hi = float(data.min()), float(data.max())
        data = (data - lo) / max(hi - lo, 1e-8)

        if data.ndim == 3:
            self.ndim = 3
            self.shape = data.shape
            self.n_channels = 1
            coords = _make_coords(self.shape)
            self.coords = coords.reshape(-1, 3)
            self.values = torch.tensor(data.reshape(-1, 1))
        elif data.ndim == 4:
            self.ndim = 3
            self.shape = data.shape[:3]
            self.n_channels = data.shape[3]
            coords = _make_coords(self.shape)
            self.coords = coords.reshape(-1, 3)
            self.values = torch.tensor(data.reshape(-1, self.n_channels))
        else:
            raise ValueError(f"Unsupported NIfTI dimensionality: {data.ndim}")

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
