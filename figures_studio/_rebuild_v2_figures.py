"""Rebuild all 7 figures for 39_J30_Magnetic_Nanofluid_Crossover using Q1 Studio V2."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

STUDIO_DIR = Path(__file__).resolve().parent
PAPER_DIR = STUDIO_DIR.parent
V2_SHARED = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
OVERLEAF_DIR = PAPER_DIR / "overleaf_package"


def main() -> None:
    compile_tikz = V2_SHARED / "compile_tikz.py"
    sub1 = STUDIO_DIR / "fig1"
    subprocess.run(
        [
            sys.executable,
            str(compile_tikz),
            str(sub1 / "fig1.tikz.tex"),
            str(sub1),
            "fig1",
            "--overleaf-pdf",
            str(OVERLEAF_DIR / "fig1.pdf"),
            "--dpi",
            "600",
        ],
        check=True,
    )
    for ext in ("pdf", "png", "svg"):
        if (sub1 / f"fig1.{ext}").exists():
            shutil.copy2(sub1 / f"fig1.{ext}", STUDIO_DIR / f"fig1.{ext}")

    for stem in ("fig2", "fig3", "fig4", "fig5", "fig6", "fig7"):
        sub = STUDIO_DIR / stem
        subprocess.run([sys.executable, str(sub / "script.py")], check=True)
        for ext in ("pdf", "png", "svg"):
            if (sub / f"{stem}.{ext}").exists():
                shutil.copy2(sub / f"{stem}.{ext}", STUDIO_DIR / f"{stem}.{ext}")


if __name__ == "__main__":
    main()
