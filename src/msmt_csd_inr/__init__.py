"""msmt_csd_inr — Implicit Neural Representation for diffusion MRI.

Primary public API
------------------
>>> from msmt_csd_inr import TrainConfig, train
>>> cfg = TrainConfig(image="fod.nii.gz", output="out/", epochs=100)
>>> ckpt_path = train(cfg)          # returns Path to saved .pt checkpoint

For the inference server:
>>> from msmt_csd_inr import app    # FastAPI application object
"""

from .train_image import TrainConfig, train
from .image_inr_model import ImageINR
from .image_dataset import ImageDataset
from .api_server import app

__all__ = [
    "TrainConfig",
    "train",
    "ImageINR",
    "ImageDataset",
    "app",
]
