"""
run_seeds_extra.py
==================
Same as run_seeds.py but for the extra backbones (train_extra.py).
Writes seed_summary_extra.md/.json so seed_summary.md is never overwritten.

Examples:
    python run_seeds_extra.py --seeds 42 43 44 --modes convnext_tiny
    python run_seeds_extra.py --skip_train          # only re-aggregate finished runs

Use the same dataset switch as before:  $env:RETINA_DATASET = "three"
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np

from config import CFG
from model_extra import EXTRA_MODES


def run_name(mode: str, seed: int) -> str:
    return f"{mode}_seed{seed}"


def metrics_path(name: str) -> str:
    return os.path.join(CFG.output_dir, name, "test_metrics.json")


def mean_std(values):
    arr = np.array(values, dtype=float)
    std = arr.std(ddof=1) if len(arr) > 1 else 0.0
    return float(arr.mean()), float(std)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--modes", type=str, nargs="+", default=["convnext_tiny"],
                    choices=list(EXTRA_MODES))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--skip_train", action="store_true")
    args = ap.parse_args()

    summary = {}

    for mode in args.modes:
        results = []
        for seed in args.seeds:
            name = run_name(mode, seed)
            if not args.skip_train and not os.path.exists(metrics_path(name)):
                cmd = [sys.executable, "train_extra.py", "--seed", str(seed),
                       "--run_name", name, "--model_mode", mode]
                if args.epochs:
                    cmd += ["--epochs", str(args.epochs)]
                print(f"\n=== Running {name} ===\n{' '.join(cmd)}")
                subprocess.run(cmd, check=True)

            if os.path.exists(metrics_path(name)):
                with open(metrics_path(name)) as f:
                    results.append(json.load(f))
            else:
                print(f"[warn] no metrics found for {name}; skipping in summary")

        if not results:
            continue

        acc_m, acc_s = mean_std([r["test_accuracy"] for r in results])
        f1_m, f1_s = mean_std([r["test_macro_f1"] for r in results])
        per_class = {}
        for c in CFG.class_names:
            per_class[c] = {
                "recall": mean_std([r["per_class_metrics"][c]["recall"] for r in results]),
                "f1": mean_std([r["per_class_metrics"][c]["f1_score"] for r in results]),
            }
        summary[mode] = {
            "n_runs": len(results),
            "seeds": [r["seed"] for r in results],
            "accuracy": [acc_m, acc_s],
            "macro_f1": [f1_m, f1_s],
            "per_class": per_class,
        }

    if not summary:
        print("Nothing to summarise.")
        return

    lines = ["| Model | Runs | Accuracy (%) | Macro-F1 |", "|---|---|---|---|"]
    for mode, s in summary.items():
        lines.append(
            f"| {mode} | {s['n_runs']} | {s['accuracy'][0]*100:.2f} +/- {s['accuracy'][1]*100:.2f} "
            f"| {s['macro_f1'][0]:.3f} +/- {s['macro_f1'][1]:.3f} |"
        )
    lines += ["", "Per-class F1 (mean +/- std):", "",
              "| Model | " + " | ".join(CFG.class_names) + " |",
              "|---|" + "---|" * len(CFG.class_names)]
    for mode, s in summary.items():
        cells = [f"{s['per_class'][c]['f1'][0]:.3f} +/- {s['per_class'][c]['f1'][1]:.3f}"
                 for c in CFG.class_names]
        lines.append(f"| {mode} | " + " | ".join(cells) + " |")

    text = "\n".join(lines)
    print("\n" + text)

    with open(os.path.join(CFG.output_dir, "seed_summary_extra.md"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(CFG.output_dir, "seed_summary_extra.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved to {CFG.output_dir}/seed_summary_extra.md and .json")


if __name__ == "__main__":
    main()