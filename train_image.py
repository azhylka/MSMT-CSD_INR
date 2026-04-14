#!/usr/bin/env python3
"""Root-level wrapper — delegates to the installed package.

Run as:
    python train_image.py --image path/to/image.nii.gz --output out/
or use the installed entry point:
    train-inr --image path/to/image.nii.gz --output out/
"""
from msmt_csd_inr.train_image import main

if __name__ == "__main__":
    main()
