"""
checkpoint.py
=============
Section 5: Critical Checkpointing & Resume System.

Built for shared lab hardware where a job can be pre-empted, the machine
can reboot, or someone else's job can bump yours off the GPU. Re-running
the exact same training command picks up from where it left off.

REVISED:
  * "best" is now judged by a single monitored metric (validation
    macro-F1 by default) instead of accuracy -- the classes are imbalanced
    and accuracy is dominated by Normal.
  * The manager owns the best-metric / best-epoch bookkeeping, so the value
    stored inside each checkpoint is always current (previously it lagged
    one improvement behind).
  * Checkpoints are written atomically (temp file + rename), so a crash in
    the middle of a save can't leave a corrupted file.
"""

import os
from typing import Dict, List, Optional

import torch


def _atomic_save(obj, path: str) -> None:
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


class CheckpointManager:
    """
    Handles:
      * writing `latest_checkpoint.pth` at the end of every epoch,
      * writing `best_model.pth` whenever the monitored metric improves,
      * auto-resuming (model / optimizer / scheduler / history / best
        metric / best epoch) if a checkpoint already exists.
    """

    def __init__(
        self,
        checkpoint_dir: str,
        latest_name: str = "latest_checkpoint.pth",
        best_name: str = "best_model.pth",
        metric_name: str = "val_macro_f1",
    ):
        self.checkpoint_dir = checkpoint_dir
        self.latest_path = os.path.join(checkpoint_dir, latest_name)
        self.best_path = os.path.join(checkpoint_dir, best_name)
        self.metric_name = metric_name
        self.best_metric = -1.0      # any real metric (>= 0) beats this
        self.best_epoch = 0
        os.makedirs(checkpoint_dir, exist_ok=True)

    # ------------------------------------------------------------------ #
    def save(
        self,
        epoch: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        metric: float,
        train_history: Dict[str, List[float]],
    ) -> bool:
        """
        Save the latest state every epoch; also save best_model.pth if
        `metric` improved. Returns True if this epoch is the new best.
        """
        is_best = metric > self.best_metric
        if is_best:
            self.best_metric = float(metric)
            self.best_epoch = epoch

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "metric_name": self.metric_name,
            "last_metric": float(metric),
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "train_history": train_history,
        }
        _atomic_save(state, self.latest_path)
        if is_best:
            _atomic_save(state, self.best_path)
        return is_best

    # ------------------------------------------------------------------ #
    def load_latest(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler=None,
        map_location: str = "cpu",
    ) -> Dict:
        """
        Loads `latest_checkpoint.pth` into model/optimizer/scheduler in
        place and returns start_epoch, best_metric, best_epoch and history.
        Fresh-run defaults are returned if no checkpoint exists.
        """
        if not os.path.exists(self.latest_path):
            print("[CheckpointManager] No checkpoint found. Initializing new training session from Epoch 1.")
            return {
                "start_epoch": 1,
                "best_metric": self.best_metric,
                "best_epoch": self.best_epoch,
                "train_history": {},
            }

        ckpt = torch.load(self.latest_path, map_location=map_location)
        model.load_state_dict(ckpt["model_state_dict"])

        if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])

        if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])

        start_epoch = ckpt["epoch"] + 1
        self.best_metric = float(ckpt.get("best_metric", ckpt.get("best_val_acc", -1.0)))
        self.best_epoch = int(ckpt.get("best_epoch", ckpt["epoch"]))

        print(
            f"[CheckpointManager] Resuming from Epoch {start_epoch}; best "
            f"{self.metric_name} so far {self.best_metric:.4f} (epoch {self.best_epoch})"
        )

        return {
            "start_epoch": start_epoch,
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "train_history": ckpt.get("train_history", {}),
        }

    # ------------------------------------------------------------------ #
    def load_best(self, model: torch.nn.Module, map_location: str = "cpu") -> Dict:
        """Load best_model.pth into `model`; returns {'epoch', 'best_metric'}."""
        if not os.path.exists(self.best_path):
            raise FileNotFoundError(f"No best checkpoint found at {self.best_path}")
        ckpt = torch.load(self.best_path, map_location=map_location)
        model.load_state_dict(ckpt["model_state_dict"])
        meta = {
            "epoch": int(ckpt["epoch"]),
            "best_metric": float(ckpt.get("best_metric", ckpt.get("best_val_acc", float("nan")))),
        }
        print(
            f"[CheckpointManager] Loaded best model from epoch {meta['epoch']} "
            f"({self.metric_name} {meta['best_metric']:.4f})."
        )
        return meta