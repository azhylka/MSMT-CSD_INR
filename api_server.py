#!/usr/bin/env python3
"""Root-level wrapper — delegates to the installed package.

Run as:
    python api_server.py --model output/model.pt
or use the installed entry point:
    inr-api-server --model output/model.pt
"""
from msmt_csd_inr.api_server import main

if __name__ == "__main__":
    main()
