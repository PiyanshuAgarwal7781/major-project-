"""
xai_gallery.py
==============
Saves attention overlays for a handful of test-split images per class, so
you can check by eye that the model looks at the optic disc, vessels and
lesions -- not at the image border or background (a sign of shortcuts).

    python xai_gallery.py                          # uses ./checkpoints/best_model.pth
    python xai_gallery.py --run_name hybrid_seed42 --n_per_class 6
    python xai_gallery.py --include_errors         # also save misclassified cases

Output: outputs/[<run_name>/]xai_gallery/{correct,errors}/<class>/*.png
Works for model modes "hybrid" and "concat" (both branches needed).
"""

import argparse
import os
import random

import torch

from config import CFG
from checkpoint import CheckpointManager
from dataset import ManifestDataset
from model import build_model
from preprocessing import build_transforms
from xai import generate_attention_heatmap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", type=str, default=None)
    ap.add_argument("--model_mode", type=str, default="hybrid", choices=["hybrid", "concat"])
    ap.add_argument("--n_per_class", type=int, default=4)
    ap.add_argument("--include_errors", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if CFG.norm_mean is None:
        raise SystemExit("Run `python compute_dataset_stats.py` first.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    CFG.model_mode = args.model_mode

    ckpt_dir = os.path.join(CFG.checkpoint_dir, args.run_name) if args.run_name else CFG.checkpoint_dir
    out_root = os.path.join(CFG.output_dir, args.run_name) if args.run_name else CFG.output_dir
    out_dir = os.path.join(out_root, "xai_gallery")

    _, eval_tf = build_transforms(CFG)
    test_set = ManifestDataset(
        CFG.train_root, os.path.join(CFG.splits_dir, "test.csv"),
        CFG.class_names, transform=eval_tf,
    )

    model = build_model(CFG).to(device)
    CheckpointManager(ckpt_dir, CFG.latest_ckpt_name, CFG.best_ckpt_name).load_best(
        model, map_location=device)
    model.eval()

    buckets = ["correct"] + (["errors"] if args.include_errors else [])
    counts = {(b, c): 0 for b in buckets for c in range(len(CFG.class_names))}
    target = args.n_per_class * len(counts)

    order = list(range(len(test_set)))
    random.Random(args.seed).shuffle(order)

    saved = 0
    for i in order:
        if saved >= target:
            break
        image, label, path = test_set[i]
        with torch.no_grad():
            pred = int(model(image.unsqueeze(0).to(device)).argmax(dim=1).item())

        bucket = "correct" if pred == label else "errors"
        if bucket not in buckets or counts[(bucket, label)] >= args.n_per_class:
            continue

        true_name = CFG.class_names[label]
        res = generate_attention_heatmap(
            model=model,
            image_path=path,
            transform=eval_tf,
            class_names=CFG.class_names,
            device=device,
            save_path=os.path.join(
                out_dir, bucket, true_name,
                f"{os.path.splitext(os.path.basename(path))[0]}_pred-{CFG.class_names[pred]}.png",
            ),
        )
        counts[(bucket, label)] += 1
        saved += 1
        print(f"[{bucket}] true={true_name} pred={res['predicted_class']} "
              f"conf={res['confidence']*100:.1f}%  ({saved}/{target})")

    print(f"\nSaved {saved} overlays to {out_dir}")


if __name__ == "__main__":
    main()