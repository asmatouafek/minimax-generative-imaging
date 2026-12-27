"""Run Experiment 3: 28x28 Multi-Modal Imaging Benchmark & n_critic Ablation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_imaging_data
from src.plotting import (
    plot_imaging_curves,
    plot_imaging_samples_comparison,
    plot_mode_histograms,
    plot_ncritic_ablation,
    plot_real_samples_grid,
)
from src.train_images import collect_images, train_image_gan, train_mode_classifier
from src.utils import get_device, load_json, save_json


def _aggregate_metrics(runs: list[Dict[str, Any]]) -> Dict[str, float]:
    keys = [
        "ffd",
        "inception_score",
        "mode_coverage",
        "mode_kl",
        "entropy_ratio",
        "mean_confidence",
        "nn_pixel_l2",
        "pixel_diversity",
        "d_loss_osc_std",
        "g_loss_osc_std",
        "final_lip_mean",
        "final_lip_max",
        "final_exploitability",
        "runtime_sec",
    ]
    out: Dict[str, float] = {}
    for k in keys:
        vals = np.array([float(r["final_metrics"][k]) for r in runs], dtype=np.float64)
        out[f"{k}_mean"] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="28x28 game-theoretic generative imaging experiment.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "synth_shapes.json"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results"))
    parser.add_argument("--dataset", type=str, default=None, help="Override dataset ('synth_shapes' or 'mnist').")
    parser.add_argument("--quick", action="store_true", help="Fast smoke run (1 seed, fewer steps).")
    args = parser.parse_args()

    cfg = load_json(args.config)
    if args.dataset is not None:
        cfg["dataset"] = args.dataset
    if args.quick:
        cfg["seeds"] = [42]
        cfg["steps"] = 300
        cfg["eval_every"] = 100
        cfg["ablation_steps"] = 200
        cfg["classifier_epochs"] = 5

    out_dir = Path(args.out_dir)
    device = get_device(prefer_cuda=False)
    seeds = [int(s) for s in cfg["seeds"]]

    print("=== Experiment 3: 28x28 Multi-Modal Generative Imaging ===")
    train_loader, test_loader, n_classes, class_names = load_imaging_data(
        dataset=cfg["dataset"],
        n_train=int(cfg["n_train"]),
        n_test=int(cfg["n_test"]),
        batch_size=int(cfg["batch_size"]),
        seed=seeds[0],
        n_classes=int(cfg["n_classes"]),
        image_size=int(cfg["image_size"]),
    )
    real_eval = collect_images(test_loader, max_samples=int(cfg["n_eval"]))
    # Also grab labels for class exemplar gallery
    real_vis_x = test_loader.dataset.tensors[0].numpy() if hasattr(test_loader.dataset, "tensors") else real_eval.numpy()
    if hasattr(test_loader.dataset, "tensors"):
        real_vis_y = test_loader.dataset.tensors[1].numpy()
        plot_real_samples_grid(real_vis_x, real_vis_y, class_names, out_dir / "figures" / "fig3_real_dataset_samples.png")

    print(f"Training mode classifier ({cfg['dataset']}, {n_classes} classes, {cfg['classifier_epochs']} epochs)...")
    clf, clf_acc = train_mode_classifier(
        train_loader=train_loader,
        test_loader=test_loader,
        n_classes=n_classes,
        epochs=int(cfg["classifier_epochs"]),
        seed=seeds[0],
        device=device,
    )
    print(f"Mode classifier held-out test accuracy: {100.0 * clf_acc:.2f}%")

    per_method_runs: Dict[str, list[Dict[str, Any]]] = {}
    summary_stats: Dict[str, Dict[str, float]] = {}
    first_seed_grids: Dict[str, np.ndarray] = {}

    for entry in cfg["methods"]:
        m_name = entry["name"]
        n_c = int(entry["n_critic"])
        runs = []
        for s in seeds:
            tr_loader_s, _, _, _ = load_imaging_data(
                dataset=cfg["dataset"],
                n_train=int(cfg["n_train"]),
                n_test=int(cfg["n_test"]),
                batch_size=int(cfg["batch_size"]),
                seed=s,
                n_classes=int(cfg["n_classes"]),
                image_size=int(cfg["image_size"]),
            )
            print(f"  -> Training {m_name:<12} | seed={s} | n_critic={n_c} | steps={cfg['steps']}")
            res = train_image_gan(
                method=m_name,
                n_critic=n_c,
                train_loader=tr_loader_s,
                real_eval=real_eval,
                classifier=clf,
                n_classes=n_classes,
                cfg=cfg,
                seed=s,
            )
            runs.append(res)
            fm = res["final_metrics"]
            print(
                f"     FFD={fm['ffd']:.3f} | IS={fm['inception_score']:.3f} | "
                f"Modes={fm['mode_coverage']}/{n_classes} | KL={fm['mode_kl']:.3f} | "
                f"Lip={fm['final_lip_mean']:.3f} | Expl={fm['final_exploitability']:.3f} | "
                f"Time={fm['runtime_sec']:.1f}s"
            )
        per_method_runs[m_name] = runs
        summary_stats[m_name] = _aggregate_metrics(runs)
        first_seed_grids[m_name] = runs[0]["sample_grid"]

    # Ablation: WGAN-GP critic-to-generator update ratio n_c (Stackelberg approximation)
    print("\n--- WGAN-GP Stackelberg Ratio Ablation (n_critic) ---")
    ablation_results: Dict[str, dict] = {}
    for nc in cfg["ablation_n_critic"]:
        nc_int = int(nc)
        tr_loader_ab, _, _, _ = load_imaging_data(
            dataset=cfg["dataset"],
            n_train=int(cfg["n_train"]),
            n_test=int(cfg["n_test"]),
            batch_size=int(cfg["batch_size"]),
            seed=seeds[0],
            n_classes=int(cfg["n_classes"]),
            image_size=int(cfg["image_size"]),
        )
        res_ab = train_image_gan(
            method="wgan_gp",
            n_critic=nc_int,
            train_loader=tr_loader_ab,
            real_eval=real_eval,
            classifier=clf,
            n_classes=n_classes,
            cfg=cfg,
            seed=seeds[0],
            steps=int(cfg["ablation_steps"]),
        )
        ablation_results[str(nc_int)] = res_ab["final_metrics"]
        fm = res_ab["final_metrics"]
        print(
            f"  n_c={nc_int}: FFD={fm['ffd']:.3f} | Modes={fm['mode_coverage']}/{n_classes} | "
            f"KL={fm['mode_kl']:.3f} | Lip={fm['final_lip_mean']:.3f} | Time={fm['runtime_sec']:.1f}s"
        )

    # Save structured JSON & CSV summaries
    rows = []
    for m_name, st in summary_stats.items():
        row = {"method": m_name, **st}
        rows.append(row)
    csv_path = out_dir / "metrics" / "imaging_summary.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    payload = {
        "config": cfg,
        "classifier_test_accuracy": clf_acc,
        "class_names": class_names,
        "summary": summary_stats,
        "runs": {
            m: [
                {"seed": r["seed"], "n_critic": r["n_critic"], "final_metrics": r["final_metrics"], "history": r["history"]}
                for r in rs
            ]
            for m, rs in per_method_runs.items()
        },
        "ablation_n_critic": ablation_results,
    }
    save_json(payload, out_dir / "metrics" / "imaging_summary.json")

    # Generate figures
    plot_imaging_samples_comparison(
        real_imgs=real_eval.numpy(),
        method_grids=first_seed_grids,
        summary_stats=summary_stats,
        out_path=out_dir / "figures" / "fig4_imaging_samples_comparison.png",
    )
    plot_imaging_curves(per_method_runs, out_dir / "figures" / "fig5_imaging_training_curves.png")
    plot_mode_histograms(per_method_runs, class_names, out_dir / "figures" / "fig6_mode_balance_histograms.png")
    plot_ncritic_ablation(ablation_results, out_dir / "figures" / "fig7_ncritic_ablation.png")

    print("\n=== Aggregated Multi-Seed Summary ===")
    print(f"{'Method':<13} {'FFD (↓)':>15} {'IS (↑)':>13} {'Modes':>10} {'Mode KL':>13} {'Lip Mean':>13}")
    for m, st in summary_stats.items():
        print(
            f"{m:<13} {st['ffd_mean']:>6.2f} ± {st['ffd_std']:<5.2f} "
            f"{st['inception_score_mean']:>5.2f} ± {st['inception_score_std']:<4.2f} "
            f"{st['mode_coverage_mean']:>4.1f}/{n_classes:<4} "
            f"{st['mode_kl_mean']:>5.3f} ± {st['mode_kl_std']:<4.3f} "
            f"{st['final_lip_mean_mean']:>5.2f} ± {st['final_lip_mean_std']:<4.2f}"
        )


if __name__ == "__main__":
    main()
