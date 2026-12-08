"""Reproduce extracted CSVs and all V2 vector figures (fig1..fig7) for 39_J30."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
EXTRACTOR = PAPER_DIR / "experiments" / "extract_frozen_data.py"
BUILDER = PAPER_DIR / "figures_studio" / "_rebuild_v2_figures.py"


def main() -> None:
    subprocess.run([sys.executable, str(EXTRACTOR)], check=True)
    subprocess.run([sys.executable, str(BUILDER)], check=True)


if __name__ == "__main__":
    main()
