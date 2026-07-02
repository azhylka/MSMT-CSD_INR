#!/usr/bin/env python3
"""Train an Implicit Neural Representation (INR) on a 2-D image or 3-D volume.

The network learns to map normalized spatial coordinates in [-1, 1]^D to
pixel / voxel intensity values.  After training the model checkpoint is saved
together with all metadata required by the inference API.

Supported input formats
-----------------------
2-D : PNG / JPG / TIFF / BMP  (single channel or RGB)
3-D : NIfTI  (.nii or .nii.gz) — scalar intensity volume
4-D : NIfTI  (.nii or .nii.gz) — multi-channel volume, e.g. SH coefficients
      for fiber orientation distributions (FODs)

Auto-detection for 4-D NIfTI
------------------------------
When a 4-D NIfTI is supplied the script automatically sets:
  --no-normalize   (SH coefficients must not be shifted/scaled to [0, 1])
  --linear-output  (output activation must be linear, not Sigmoid)
Pass --normalize / --no-linear-output explicitly to override.

Examples
--------
# Train on a PNG image
python train_image.py --image path/to/photo.png --output output/

# Train on a 3-D NIfTI intensity volume
python train_image.py --image brain.nii.gz --output out/ \\
    --epochs 200 --lr 5e-4 --hidden-dim 512 --n-layers 6 --lpos 512

# Train on a 4-D FOD/SH NIfTI (auto-configured)
python train_image.py --image fod.nii.gz --output out/

# Force CPU training
python train_image.py --image photo.png --output out/ --device cpu
"""

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .image_dataset import ImageDataset
from .image_inr_model import ImageINR


# ---------------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class TrainConfig:
    """All hyper-parameters needed to train an Image INR.

    Mirrors the CLI arguments so the same training loop can be driven
    programmatically (e.g. from the training API server).
    """
    image: str
    output: str = "output/"
    epochs: int = 100
    lr: float = 1e-3
    batch_size: int = 131072
    hidden_dim: int = 256
    n_layers: int = 4
    lpos: int = 256
    sigma: float = 10.0
    no_gaussian: bool = False
    # None → auto-detect from file type (4-D NIfTI → False, else True)
    normalize: Optional[bool] = None
    # None → auto-detect from normalize flag
    linear_output: Optional[bool] = None
    device: Optional[str] = None
    num_workers: int = 0
    checkpoint_name: str = "model.pt"
    # Performance options
    amp: bool = True       # automatic mixed precision (fp16 on CUDA, no-op on CPU)
    compile_model: bool = False  # torch.compile — faster steady-state, ~30 s warm-up


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train an Implicit Neural Representation on an image.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--image", required=True, metavar="PATH",
                   help="Path to the input image or NIfTI volume.")
    p.add_argument("--output", default="output/", metavar="DIR",
                   help="Directory where the model checkpoint will be saved.")
    p.add_argument("--epochs", type=int, default=100,
                   help="Number of training epochs.")
    p.add_argument("--lr", type=float, default=1e-3,
                   help="Initial learning rate for Adam.")
    p.add_argument("--batch-size", type=int, default=32768,
                   help="Number of coordinate samples per training step.")
    p.add_argument("--hidden-dim", type=int, default=256,
                   help="Width of each hidden MLP layer.")
    p.add_argument("--n-layers", type=int, default=4,
                   help="Number of hidden layers (excluding input/output).")
    p.add_argument("--lpos", type=int, default=256,
                   help="Number of Fourier feature frequencies.")
    p.add_argument("--sigma", type=float, default=10.0,
                   help="Standard deviation of the Gaussian Fourier features.")
    p.add_argument("--no-gaussian", action="store_true",
                   help="Use sinusoidal positional encoding instead of "
                        "Gaussian Fourier features.")

    norm_grp = p.add_mutually_exclusive_group()
    norm_grp.add_argument(
        "--normalize", dest="normalize", action="store_true", default=None,
        help="Force value normalization to [0, 1] (default for 2-D / 3-D).",
    )
    norm_grp.add_argument(
        "--no-normalize", dest="normalize", action="store_false",
        help="Keep raw values without normalization (default for 4-D NIfTI, "
             "e.g. SH / FOD volumes whose coefficients can be negative).",
    )

    p.add_argument(
        "--linear-output", action="store_true", default=None,
        help="Use a linear (no-activation) output layer. "
             "Auto-enabled for 4-D NIfTI. Required for unbounded targets "
             "such as SH / FOD coefficients.",
    )

    p.add_argument("--device", default=None, metavar="DEVICE",
                   help="PyTorch device string (e.g. 'cuda', 'cuda:1', 'cpu'). "
                        "Auto-detected when omitted.")
    p.add_argument("--num-workers", type=int, default=0,
                   help="DataLoader worker processes.")
    p.add_argument("--checkpoint-name", default="model.pt",
                   help="Filename for the saved checkpoint.")

    amp_grp = p.add_mutually_exclusive_group()
    amp_grp.add_argument(
        "--amp", dest="amp", action="store_true", default=True,
        help="Enable automatic mixed precision (fp16 on CUDA). Default: on.",
    )
    amp_grp.add_argument(
        "--no-amp", dest="amp", action="store_false",
        help="Disable automatic mixed precision.",
    )
    p.add_argument(
        "--compile", dest="compile_model", action="store_true", default=False,
        help="JIT-compile the model with torch.compile (PyTorch 2+). "
             "Adds ~30 s warm-up but improves steady-state throughput.",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    cfg: TrainConfig,
    progress_callback: Optional[Callable[[int, int, float, float], None]] = None,
) -> Path:
    """Train the model described by *cfg* and return the checkpoint path.

    Parameters
    ----------
    cfg:
        Training configuration.
    progress_callback:
        Optional callable invoked after **every** epoch::

            callback(epoch: int, total_epochs: int, loss: float, lr: float)

        *epoch* is 1-based.  Use this to stream progress to an API caller.

    Returns
    -------
    Path
        Absolute path to the saved ``.pt`` checkpoint file.
    """
    # ------------------------------------------------------------------
    # Device
    # ------------------------------------------------------------------
    if cfg.device is not None:
        device = cfg.device
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device : {device}")

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    dataset = ImageDataset(cfg.image, normalize=cfg.normalize)
    print(
        f"Image      : {cfg.image}  |  shape {dataset.shape}  |  "
        f"{dataset.n_channels} channel(s)  |  {dataset.ndim}-D"
    )
    print(f"Normalized : {dataset.normalized}  "
          f"(offset={dataset.value_offset:.4g}, scale={dataset.value_scale:.4g})")
    print(f"Pixels     : {len(dataset):,}")

    # ------------------------------------------------------------------
    # Resolve linear_output
    # ------------------------------------------------------------------
    if cfg.linear_output is not None:
        linear_output = cfg.linear_output
    else:
        linear_output = not dataset.normalized
    print(f"Linear out : {linear_output}")

    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device != "cpu"),
    )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    model = ImageINR(
        in_dim=dataset.in_dim,
        out_channels=dataset.n_channels,
        lpos=cfg.lpos,
        hidden_dim=cfg.hidden_dim,
        n_layers=cfg.n_layers,
        sigma=cfg.sigma,
        gaussian=not cfg.no_gaussian,
        linear_output=linear_output,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params : {n_params:,}")

    # ------------------------------------------------------------------
    # Optional torch.compile (PyTorch 2+)
    # ------------------------------------------------------------------
    if cfg.compile_model:
        print("Compiling model with torch.compile …")
        model = torch.compile(model)

    # ------------------------------------------------------------------
    # Optimiser & scheduler
    # ------------------------------------------------------------------
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 1e-2
    )
    loss_fn = torch.nn.MSELoss()

    # ------------------------------------------------------------------
    # Mixed precision
    # ------------------------------------------------------------------
    use_amp = cfg.amp and "cuda" in device
    device_type = "cuda" if "cuda" in device else "cpu"
    scaler = torch.amp.GradScaler(device_type, enabled=use_amp)
    print(f"AMP    : {'fp16' if use_amp else 'off'}")

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    output_dir = Path(cfg.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nTraining for {cfg.epochs} epochs …\n")
    epoch_width = len(str(cfg.epochs))

    for epoch in range(cfg.epochs):
        model.train()
        epoch_losses: list[float] = []

        for coords, values in dataloader:
            coords = coords.to(device, non_blocking=True)
            values = values.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type, enabled=use_amp):
                pred = model(coords)
                loss = loss_fn(pred, values)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_losses.append(loss.item())

        scheduler.step()

        mean_loss = float(np.mean(epoch_losses))
        lr_now = scheduler.get_last_lr()[0]

        if progress_callback is not None:
            progress_callback(epoch + 1, cfg.epochs, mean_loss, lr_now)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"  Epoch {epoch + 1:>{epoch_width}}/{cfg.epochs}"
                f"  loss={mean_loss:.6f}  lr={lr_now:.2e}"
            )

    # ------------------------------------------------------------------
    # Save checkpoint
    # ------------------------------------------------------------------
    model_config = {
        "in_dim": dataset.in_dim,
        "out_channels": dataset.n_channels,
        "lpos": cfg.lpos,
        "hidden_dim": cfg.hidden_dim,
        "n_layers": cfg.n_layers,
        "sigma": cfg.sigma,
        "gaussian": not cfg.no_gaussian,
        "linear_output": linear_output,
    }

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "image_shape": list(dataset.shape),
        "n_channels": dataset.n_channels,
        "ndim": dataset.ndim,
        "normalized": dataset.normalized,
        "value_offset": dataset.value_offset,
        "value_scale": dataset.value_scale,
        "source_image": str(cfg.image),
    }

    ckpt_path = output_dir / cfg.checkpoint_name
    torch.save(checkpoint, ckpt_path)

    meta_path = output_dir / (Path(cfg.checkpoint_name).stem + "_meta.json")
    with open(meta_path, "w") as fh:
        json.dump(
            {k: v for k, v in checkpoint.items() if k != "model_state_dict"},
            fh,
            indent=2,
        )

    print(f"\nCheckpoint saved → {ckpt_path}")
    print(f"Metadata saved   → {meta_path}")

    return ckpt_path.resolve()


# ---------------------------------------------------------------------------

def main() -> None:
    """Console-script entry point: ``train-inr``."""
    args = parse_args()
    cfg = TrainConfig(
        image=args.image,
        output=args.output,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        lpos=args.lpos,
        sigma=args.sigma,
        no_gaussian=args.no_gaussian,
        normalize=args.normalize,
        linear_output=args.linear_output,
        device=args.device,
        num_workers=args.num_workers,
        checkpoint_name=args.checkpoint_name,
        amp=args.amp,
        compile_model=args.compile_model,
    )
    train(cfg)


if __name__ == "__main__":
    main()
