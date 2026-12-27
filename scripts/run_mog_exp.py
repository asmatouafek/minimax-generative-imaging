"""Run Experiment 2: 2D 8-Gaussian Ring Generative Game."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.plotting import plot_mog_results
from src.train_2d import train_mog_method
from src.utils import load_json, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="2D 8-Gaussian ring GAN experiment.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "mog_2d.json"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results"))
    args = parser.parse_args()

    cfg = load_json(args.config)
    out_dir = Path(args.out_dir)

    results = {}
    summary = {}
    print("=== Experiment 2: 2D 8-Gaussian Ring Generative Game ===")
    print(f"{'Method':<15} {'Modes':>7} {'HQ %':>8} {'Mode KL':>9} {'SWD':>8} {'MMD^2':>9} {'Exploit':>9} {'Time(s)':>8}")
    for entry in cfg["methods"]:
        name = entry["name"]
        n_critic = int(entry["n_critic"])
        res = train_mog_method(method=name, n_critic=n_critic, cfg=cfg)
        results[name] = res
        fm = res["final_metrics"]
        summary[name] = {"final_metrics": fm, "history": res["history"]}
        print(
            f"{name:<15} {fm['mode_coverage']:>4}/8  {100*fm['high_quality_rate']:>7.1f}% "
            f"{fm['mode_kl']:>9.4f} {fm['swd']:>8.4f} {fm['mmd2']:>9.4f} "
            f"{fm['final_exploitability']:>9.4f} {fm['runtime_sec']:>8.1f}"
        )

    save_json({"config": cfg, "methods": summary}, out_dir / "metrics" / "mog_summary.json")
    plot_mog_results(results, out_dir / "figures" / "fig2_mog_ring_comparison.png")


if __name__ == "__main__":
    main()
