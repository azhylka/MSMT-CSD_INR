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
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from image_dataset import ImageDataset
from image_inr_model import ImageINR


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
    p.add_argument("--batch-size", type=int, default=4096,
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
    return p.parse_args()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    # ------------------------------------------------------------------
    # Device
    # ------------------------------------------------------------------
    if args.device is not None:
        device = args.device
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device : {device}")

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    # args.normalize is None when the user supplied neither --normalize nor
    # --no-normalize; ImageDataset auto-detects based on the file type.
    dataset = ImageDataset(args.image, normalize=args.normalize)
    print(
        f"Image      : {args.image}  |  shape {dataset.shape}  |  "
        f"{dataset.n_channels} channel(s)  |  {dataset.ndim}-D"
    )
    print(f"Normalized : {dataset.normalized}  "
          f"(offset={dataset.value_offset:.4g}, scale={dataset.value_scale:.4g})")
    print(f"Pixels     : {len(dataset):,}")

    # ------------------------------------------------------------------
    # Resolve linear_output: explicit flag > auto-detect from dataset
    # ------------------------------------------------------------------
    if args.linear_output is not None:
        linear_output = args.linear_output
    else:
        # For un-normalised data (4-D NIfTI / SH) use a linear output head.
        linear_output = not dataset.normalized
    print(f"Linear out : {linear_output}")

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device != "cpu"),
    )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    model = ImageINR(
        in_dim=dataset.in_dim,
        out_channels=dataset.n_channels,
        lpos=args.lpos,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        sigma=args.sigma,
        gaussian=not args.no_gaussian,
        linear_output=linear_output,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params : {n_params:,}")

    # ------------------------------------------------------------------
    # Optimiser & scheduler
    # ------------------------------------------------------------------
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 1e-2
    )
    loss_fn = torch.nn.MSELoss()

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nTraining for {args.epochs} epochs …\n")
    for epoch in range(args.epochs):
        model.train()
        epoch_losses: list[float] = []

        for coords, values in dataloader:
            coords = coords.to(device)
            values = values.to(device)

            optimizer.zero_grad()
            pred = model(coords)
            loss = loss_fn(pred, values)
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())

        scheduler.step()

        if (epoch + 1) % 10 == 0 or epoch == 0:
            mean_loss = float(np.mean(epoch_losses))
            lr_now = scheduler.get_last_lr()[0]
            print(
                f"  Epoch {epoch + 1:>{len(str(args.epochs))}}/{args.epochs}"
                f"  loss={mean_loss:.6f}  lr={lr_now:.2e}"
            )

    # ------------------------------------------------------------------
    # Save checkpoint
    # ------------------------------------------------------------------
    model_config = {
        "in_dim": dataset.in_dim,
        "out_channels": dataset.n_channels,
        "lpos": args.lpos,
        "hidden_dim": args.hidden_dim,
        "n_layers": args.n_layers,
        "sigma": args.sigma,
        "gaussian": not args.no_gaussian,
        "linear_output": linear_output,
    }

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "image_shape": list(dataset.shape),
        "n_channels": dataset.n_channels,
        "ndim": dataset.ndim,
        "normalized": dataset.normalized,
        # Stored so callers can invert the normalization:
        #   original_value = prediction * value_scale + value_offset
        "value_offset": dataset.value_offset,
        "value_scale": dataset.value_scale,
        "source_image": str(args.image),
    }

    ckpt_path = output_dir / args.checkpoint_name
    torch.save(checkpoint, ckpt_path)

    # Also write a human-readable config alongside the checkpoint
    meta_path = output_dir / (Path(args.checkpoint_name).stem + "_meta.json")
    with open(meta_path, "w") as fh:
        json.dump(
            {k: v for k, v in checkpoint.items() if k != "model_state_dict"},
            fh,
            indent=2,
        )

    print(f"\nCheckpoint saved → {ckpt_path}")
    print(f"Metadata saved   → {meta_path}")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train(parse_args())
