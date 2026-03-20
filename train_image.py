#!/usr/bin/env python3
"""Train an Implicit Neural Representation (INR) on a 2-D image or 3-D volume.

The network learns to map normalized spatial coordinates in [-1, 1]^D to
pixel / voxel intensity values.  After training the model checkpoint is saved
together with all metadata required by the inference API.

Supported input formats
-----------------------
2-D : PNG / JPG / TIFF / BMP  (single channel or RGB)
3-D : NIfTI  (.nii or .nii.gz)

Examples
--------
# Train on a PNG image
python train_image.py --image path/to/photo.png --output output/

# Train on a 3-D NIfTI volume with custom hyperparameters
python train_image.py --image brain.nii.gz --output out/ \\
    --epochs 200 --lr 5e-4 --hidden-dim 512 --n-layers 6 --lpos 512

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
    dataset = ImageDataset(args.image)
    print(
        f"Image  : {args.image}  |  shape {dataset.shape}  |  "
        f"{dataset.n_channels} channel(s)  |  {dataset.ndim}-D"
    )
    print(f"Pixels : {len(dataset):,}")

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
    }

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "image_shape": list(dataset.shape),
        "n_channels": dataset.n_channels,
        "ndim": dataset.ndim,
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
