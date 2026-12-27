"""Master entry point to reproduce all three experiments and generate all figures."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_step(script_name: str) -> None:
    cmd = [sys.executable, str(ROOT / "scripts" / script_name)]
    print(f"\n>>> Running {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(ROOT), check=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Step failed: {script_name}")


def main() -> None:
    run_step("run_bilinear_exp.py")
    run_step("run_mog_exp.py")
    run_step("run_imaging_exp.py")
    print("\nAll experiments completed successfully. Outputs saved to results/.")


if __name__ == "__main__":
    main()
