#!/usr/bin/env python3
"""Run the project's Rebot composition CLI from any working directory."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

if __name__ == '__main__':
    os.chdir(ROOT)
    from evo_rlt.cli.rebot import main
    raise SystemExit(main())
