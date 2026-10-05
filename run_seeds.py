"""
run_seeds.py
============
Runs train.py for several training seeds (and optionally several model
variants) on the SAME fixed data split, then reports mean +/- std.

Examples:
    python run_seeds.py                                   # hybrid, seeds 42 43 44
    python run_seeds.py --seeds 42 43 44 --modes hybrid concat cnn_only swin_only
    python run_seeds.py --skip_train                      # only re-aggregate finished runs

Each run lives in checkpoints/<mode>_seed<S>/ and outputs/<mode>_seed<S>/.
A run whose outputs/<run>/test_metrics.json already exists is skipped, and an
interrupted run resumes from its own latest checkpoint.

Writes outputs/seed_summary.md and outputs/seed_summary.json.

NOTE: one run takes hours. 3 seeds x 4 variants = 12 runs -- start with
hybrid x 3 seeds, and run the ablations with fewer seeds if time is short.
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np

from config import CFG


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
    ap.add_argument("--modes", type=str, nargs="+", default=["hybrid"],
                    choices=["hybrid", "concat", "cnn_only", "swin_only"])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--skip_train", action="store_true")
    args = ap.parse_args()

    summary = {}

    for mode in args.modes:
        results = []
        for seed in args.seeds:
            name = run_name(mode, seed)
            if not args.skip_train and not os.path.exists(metrics_path(name)):
                cmd = [sys.executable, "train.py", "--seed", str(seed),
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

    with open(os.path.join(CFG.output_dir, "seed_summary.md"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(CFG.output_dir, "seed_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved to {CFG.output_dir}/seed_summary.md and .json")


if __name__ == "__main__":
    main()