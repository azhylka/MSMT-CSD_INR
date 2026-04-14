#!/usr/bin/env python3
"""Root-level wrapper — delegates to the installed package.

Run as:
    python main.py
or use the installed entry point:
    msmt-csd-train
"""
from msmt_csd_inr.msmt_main import main

if __name__ == "__main__":
    main()
