#!/usr/bin/env python3
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cloud_chamber_cv.cli import main


if __name__ == "__main__":
    sys.argv.insert(1, "generate-synthetic")
    main()
