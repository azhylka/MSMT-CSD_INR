#!/usr/bin/env python3
"""Root-level wrapper — delegates to the installed package.

Run as:
    python upsample_nifti.py --input fod.nii.gz --output fod_2x.nii.gz --voxel-size 0.5
or use the installed entry point:
    upsample-nifti --input fod.nii.gz --output fod_2x.nii.gz --voxel-size 0.5
"""
from msmt_csd_inr.upsample_nifti import main

if __name__ == "__main__":
    main()
