"""
train.py
========
Main entry point: wires together preprocessing, dataset, model, loss,
optimizer/scheduler, checkpointing, and post-training evaluation/XAI.

Order of operations (once):
    python split_dataset.py
    python compute_dataset_stats.py
    python train.py

Data protocol:
    train -> weight updates
    val   -> per-epoch monitoring, best-checkpoint selection (macro-F1),
             early stopping
    test  -> touched ONLY once, after training, for the final report

Useful flags:
    --seed 43                    training seed (the split itself is fixed)
    --run_name hybrid_seed43     separate checkpoints/ and outputs/ subfolders
    --model_mode hybrid|concat|cnn_only|swin_only   (ablations)
    --patience 10 --min_epochs 10                    early stopping

Re-running the exact same command after an interruption auto-resumes from
`<checkpoint_dir>/latest_checkpoint.pth`.
"""

import argparse
import json
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from config import CFG
from checkpoint import CheckpointManager
from dataset import make_subsets_from_manifest, compute_class_weights
from losses import build_criterion
from metrics import full_evaluation_report
from model import build_model, VALID_MODES
from preprocessing import build_transforms
from xai import generate_attention_heatmap
from paper_generator import generate_ieee_sections


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Train Retinal-SwinNet")
    parser.add_argument("--train_root", type=str, default=CFG.train_root)
    parser.add_argument("--splits_dir", type=str, default=CFG.splits_dir)
    parser.add_argument("--epochs", type=int, default=CFG.num_epochs)
    parser.add_argument("--batch_size", type=int, default=CFG.batch_size)
    parser.add_argument("--swin_variant", type=str, default=CFG.swin_backbone_name,
                        choices=["swin_t", "swin_b"])
    parser.add_argument("--model_mode", type=str, default=CFG.model_mode, choices=list(VALID_MODES))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--patience", type=int, default=CFG.early_stop_patience)
    parser.add_argument("--min_epochs", type=int, default=CFG.min_epochs)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def run_epoch(model, loader, criterion, optimizer, device, train: bool, num_classes: int):
    """One pass over `loader`. Returns (loss, accuracy, macro_f1)."""
    model.train() if train else model.eval()

    total_loss, total_samples = 0.0, 0
    all_preds, all_labels = [], []
    context = torch.enable_grad() if train else torch.no_grad()

    with context:
        for images, labels, _ in loader:
            images, labels = images.to(device), labels.to(device)

            if train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if train:
                loss.backward()
                optimizer.step()

            preds = logits.argmax(dim=1)
            total_loss += loss.item() * images.size(0)
            total_samples += images.size(0)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    acc = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(
        y_true, y_pred, average="macro",
        labels=list(range(num_classes)), zero_division=0,
    ))
    return total_loss / total_samples, acc, macro_f1


def plot_history(history, save_path: str):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key, title in zip(
        axes, ("loss", "acc", "f1"), ("Loss", "Accuracy", "Macro-F1")
    ):
        ax.plot(epochs, history[f"train_{key}"], label="train")
        ax.plot(epochs, history[f"val_{key}"], label="val")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def main():
    args = parse_args()

    seed = args.seed if args.seed is not None else CFG.seed
    set_seed(seed)
    CFG.seed = seed
    CFG.model_mode = args.model_mode
    CFG.swin_backbone_name = args.swin_variant

    if args.run_name:
        CFG.checkpoint_dir = os.path.join(CFG.checkpoint_dir, args.run_name)
        CFG.output_dir = os.path.join(CFG.output_dir, args.run_name)
    os.makedirs(CFG.checkpoint_dir, exist_ok=True)
    os.makedirs(CFG.output_dir, exist_ok=True)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Setup] device={device}  mode={CFG.model_mode}  swin={CFG.swin_backbone_name}  seed={seed}")
    print(f"[Setup] checkpoints -> {CFG.checkpoint_dir} | outputs -> {CFG.output_dir}")

    if CFG.norm_mean is None:
        raise SystemExit(
            "No valid normalization stats for the current preprocessing settings.\n"
            "Run `python compute_dataset_stats.py` first (needs data/splits/train.csv)."
        )

    # ------------------------------------------------------------------ #
    # Data  (train / val / test from data/splits/*.csv)
    # ------------------------------------------------------------------ #
    train_tf, eval_tf = build_transforms(CFG)
    train_set, val_set, test_set = make_subsets_from_manifest(
        train_root=args.train_root,
        splits_dir=args.splits_dir,
        class_names=CFG.class_names,
        train_transform=train_tf,
        eval_transform=eval_tf,
    )
    print(f"[Data] train={len(train_set)}  val={len(val_set)}  test={len(test_set)}")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=CFG.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=CFG.num_workers, pin_memory=True)
    # Test loader is only used after training finishes.
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                             num_workers=CFG.num_workers, pin_memory=True)

    # Class weights from the TRAIN split only (no leakage).
    class_weights = compute_class_weights(train_set, CFG.num_classes)
    print(f"[Data] class weights (inverse frequency): {class_weights.tolist()}")

    # ------------------------------------------------------------------ #
    # Model / loss / optimizer / scheduler
    # ------------------------------------------------------------------ #
    model = build_model(CFG).to(device)
    criterion = build_criterion(CFG, class_weights).to(device)

    param_groups = model.get_param_groups(
        lr_head=CFG.lr_head, lr_backbone=CFG.lr_backbone, weight_decay=CFG.weight_decay
    )
    optimizer = torch.optim.AdamW(param_groups)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=CFG.scheduler_T0, T_mult=CFG.scheduler_Tmult
    )

    # ------------------------------------------------------------------ #
    # Checkpointing / auto-resume (Section 5)
    # ------------------------------------------------------------------ #
    ckpt_manager = CheckpointManager(
        checkpoint_dir=CFG.checkpoint_dir,
        latest_name=CFG.latest_ckpt_name,
        best_name=CFG.best_ckpt_name,
        metric_name="val_macro_f1",
    )
    resume_state = ckpt_manager.load_latest(model, optimizer, scheduler, map_location=device)
    start_epoch = resume_state["start_epoch"]
    history = resume_state["train_history"]
    for k in ("train_loss", "val_loss", "train_acc", "val_acc", "train_f1", "val_f1"):
        history.setdefault(k, [])

    # ------------------------------------------------------------------ #
    # Training loop (early stopping on val macro-F1)
    # ------------------------------------------------------------------ #
    for epoch in range(start_epoch, args.epochs + 1):
        last_done = epoch - 1
        if last_done >= args.min_epochs and (last_done - ckpt_manager.best_epoch) >= args.patience:
            print(f"[EarlyStop] no val macro-F1 improvement for {args.patience} epochs "
                  f"(best epoch {ckpt_manager.best_epoch}). Stopping.")
            break

        t0 = time.time()

        train_loss, train_acc, train_f1 = run_epoch(
            model, train_loader, criterion, optimizer, device, True, CFG.num_classes)
        val_loss, val_acc, val_f1 = run_epoch(
            model, val_loader, criterion, optimizer, device, False, CFG.num_classes)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["train_f1"].append(train_f1)
        history["val_f1"].append(val_f1)

        is_best = ckpt_manager.save(
            epoch=epoch, model=model, optimizer=optimizer, scheduler=scheduler,
            metric=val_f1, train_history=history,
        )

        print(
            f"[Epoch {epoch:03d}/{args.epochs}] "
            f"train_loss={train_loss:.4f} acc={train_acc*100:.2f}% f1={train_f1:.3f} | "
            f"val_loss={val_loss:.4f} acc={val_acc*100:.2f}% f1={val_f1:.3f} | "
            f"{time.time() - t0:.1f}s"
        )
        if is_best:
            print(f"  -> New best val macro-F1: {val_f1:.4f} (best_model.pth updated)")

    if history["train_loss"]:
        plot_history(history, os.path.join(CFG.output_dir, "training_curves.png"))

    # ------------------------------------------------------------------ #
    # Final evaluation on the held-out test split, using the best checkpoint
    # ------------------------------------------------------------------ #
    print("\n[Eval] Loading best checkpoint for final test-set evaluation...")
    meta = ckpt_manager.load_best(model, map_location=device)

    report = full_evaluation_report(
        model=model,
        test_loader=test_loader,
        class_names=CFG.class_names,
        device=device,
        output_dir=CFG.output_dir,
    )
    report["best_epoch"] = meta["epoch"]
    report["best_val_macro_f1"] = meta["best_metric"]

    metrics_out = {
        "seed": seed,
        "model_mode": CFG.model_mode,
        "swin_variant": CFG.swin_backbone_name,
        "best_epoch": meta["epoch"],
        "best_val_macro_f1": meta["best_metric"],
        "test_accuracy": report["overall_test_accuracy"],
        "test_macro_f1": report["macro_f1"],
        "per_class_metrics": report["per_class_metrics"],
        "per_class_roc_auc": report["per_class_roc_auc"],
        "n_train": len(train_set),
        "n_val": len(val_set),
        "n_test": len(test_set),
    }
    with open(os.path.join(CFG.output_dir, "test_metrics.json"), "w") as f:
        json.dump(metrics_out, f, indent=2, default=float)
    print(f"[Eval] metrics saved to {CFG.output_dir}/test_metrics.json")

    # ------------------------------------------------------------------ #
    # XAI example on one held-out image (needs both branches' features)
    # ------------------------------------------------------------------ #
    if len(test_set) > 0 and CFG.model_mode in ("hybrid", "concat"):
        sample_path, _ = test_set.samples[0]
        xai_result = generate_attention_heatmap(
            model=model,
            image_path=sample_path,
            transform=eval_tf,
            class_names=CFG.class_names,
            device=device,
            save_path=f"{CFG.output_dir}/sample_attention_overlay.png",
        )
        print(f"\n[XAI] Sample prediction: {xai_result['predicted_class']} "
              f"(confidence {xai_result['confidence']*100:.1f}%) "
              f"-> saved overlay to {CFG.output_dir}/sample_attention_overlay.png")

    # ------------------------------------------------------------------ #
    # IEEE paper section draft (Section 7)
    # ------------------------------------------------------------------ #
    paper_text = generate_ieee_sections(cfg=CFG, report=report)
    paper_path = f"{CFG.output_dir}/ieee_paper_draft.md"
    with open(paper_path, "w", encoding="utf-8") as f:
        f.write(paper_text)
    print(f"[Paper] Draft IEEE sections written to {paper_path}")


if __name__ == "__main__":
    main()