import gc
import os
import time
from pt_lgcnn.data.datasets import DatasetType
from pt_lgcnn.visualization import visualize_outputs
from pt_lgcnn.unet.losses import (
    CHANNELWISE_EVAL_NAMES,
    EVAL_METRIC_NAMES,
    get_eval_metrics,
    make_pat_loss,
)
from pt_lgcnn.unet.model import weights_init
from pt_lgcnn.utils import logging as log  # noqa: F401
from pt_lgcnn.utils.utils_args import load_yaml, save_yaml
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import HuberLoss, Module, modules
from torch.optim import SGD, Adam, AdamW, Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


def is_improvement(loss: float, best: float, mode: str, threshold: float) -> bool:
    """Same rule as ReduceLROnPlateau (threshold_mode="rel"): better than ``best`` by more than ``threshold`` relative."""
    if mode == "max":
        return loss > best * (1 + threshold)
    return loss < best * (1 - threshold)


_OPTIMIZERS: dict[str, type[Optimizer]] = {
    "adam": Adam,
    "adamw": AdamW,
    "sgd": SGD,
}


def _tqdm_kwargs(**defaults) -> dict:
    """Progress-bar defaults that ``TQDM_<NAME>`` environment variables can override.

    tqdm applies ``TQDM_*`` env vars only to arguments that are not passed explicitly, so
    drop our default whenever the matching env var is set (``TQDM_NCOLS`` also drops
    ``dynamic_ncols``). E.g. ``TQDM_DISABLE=1`` or ``TQDM_NCOLS=80`` for tmux / log files.
    """
    if "TQDM_NCOLS" in os.environ:
        defaults.pop("dynamic_ncols", None)
    return {k: v for k, v in defaults.items() if f"TQDM_{k.upper()}" not in os.environ}


def resolve_optimizer(name: str | type[Optimizer]) -> type[Optimizer]:
    """Map YAML ``optimizer`` string (or class) to a ``torch.optim`` class."""
    if isinstance(name, type):
        return name
    key = str(name).strip().lower()
    if key not in _OPTIMIZERS:
        raise ValueError(f"Unknown optimizer '{name}'. Choose from: {sorted(_OPTIMIZERS)}")
    return _OPTIMIZERS[key]


@dataclass
class Trainer:
    model: Module
    loss_func: modules.loss._Loss
    finetune: bool
    best_model_params: dict | None = None

    def __post_init__(self):
        # UNet.__init__ applies kaiming first; overwrite with the trained recipe
        # (N(0, 0.02)). Leaving kaiming alone makes early outputs leave [0, 1]
        # and explode after Rescale denormalization.
        if not self.finetune:
            self.model.apply(weights_init)
        self.metrics: dict = {
            "Huber": HuberLoss(),
        }

    def train(self, datasetType: DatasetType, train_dataloader: DataLoader, val_dataloader: DataLoader, args: dict):
        start_time = time.perf_counter()
        # initialize tensorboard
        writer = SummaryWriter(args["destination"])
        device = args["device"]

        # Calculate parameter counts
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        log.info(f"Total Parameters: {total_params:,}, Trainable: {trainable_params:,}")

        epochs = tqdm(
            range(args["epochs"]), "CNN Training Epochs", unit="epoch", **_tqdm_kwargs(dynamic_ncols=True, leave=True)
        )
        self.best_model_params = None

        # Assume noisy data
        scheduler = args["scheduler"]
        improvement_mode, improvement_threshold = scheduler.mode, scheduler.threshold
        early_stop_patience = scheduler.patience * scheduler.early_stop_patience_multiplier
        optimizer_cls = resolve_optimizer(args["optimizer"])
        self.opt = optimizer_cls(
            self.model.parameters(), lr=scheduler.init_lr, weight_decay=scheduler.weight_decay
        )
        log.info(f"Optimizer: {optimizer_cls.__name__} (weight_decay={scheduler.weight_decay})")

        scheduler = ReduceLROnPlateau(
            self.opt,
            mode=scheduler.mode,
            factor=scheduler.factor,
            patience=scheduler.patience,
            threshold=scheduler.threshold,
            min_lr=scheduler.min_lr,
        )

        early_stop_counter = 0

        try:
            for epoch in epochs:
                epoch_start = time.perf_counter()
                # Training
                self.model.train()
                train_epoch_loss, other_losses_train = self.run_epoch(train_dataloader, device)

                # Validation — keep eval mode (including BatchNorm running stats)
                self.model.eval()
                val_epoch_loss, other_losses_val = self.run_epoch(val_dataloader, device)

                scheduler.step(val_epoch_loss)

                # Logging
                for metric_name, metric_value in other_losses_val.items():
                    writer.add_scalar(f"val {metric_name}", metric_value, epoch)
                for metric_name, metric_value in other_losses_train.items():
                    writer.add_scalar(f"train {metric_name}", metric_value, epoch)

                writer.add_scalar("train_loss", train_epoch_loss, epoch)
                writer.add_scalar("val_loss", val_epoch_loss, epoch)
                writer.add_scalar("learning_rate", self.opt.param_groups[0]["lr"], epoch)
                current_lr = self.opt.param_groups[0]["lr"]
                epochs.set_postfix_str(
                    f"train loss: {train_epoch_loss:.2e}, val loss: {val_epoch_loss:.2e}, lr: {current_lr:.1e}"
                )
                log.info(
                    f"Epoch {epoch + 1}/{args['epochs']}: train loss {train_epoch_loss:.3e}, "
                    f"val loss {val_epoch_loss:.3e}, lr {current_lr:.1e}, {time.perf_counter() - epoch_start:.1f} s"
                )

                # Keep best model (same relative threshold as the LR scheduler)
                if self.best_model_params is None or is_improvement(
                    val_epoch_loss, self.best_model_params["loss"], improvement_mode, improvement_threshold
                ):
                    self.best_model_params = {
                        "epoch": epoch,
                        "loss": val_epoch_loss,
                        "train loss": train_epoch_loss,
                        "val_loss": val_epoch_loss,
                        "state_dict": deepcopy(self.model.state_dict()),
                        "optimizer": deepcopy(self.opt.state_dict()),
                        "training time in sec": (time.perf_counter() - start_time),
                    }
                    early_stop_counter = 0
                else:
                    early_stop_counter += 1
                    log.info(f"No improvement for {early_stop_counter}/{early_stop_patience} epochs.")

                    if early_stop_patience <= early_stop_counter:
                        log.info(
                            f"\nEarly stopping triggered! No improvement in validation loss for {early_stop_patience} consecutive epochs."
                        )
                        break
                if self.best_model_params is not None and args["visualize_epochs"]:
                    with torch.no_grad():
                        model_tmp = deepcopy(self.model)
                        visualize_outputs(
                            datasetType,
                            model_tmp,
                            val_dataloader,
                            args,
                            plot_path=args["destination"] / f"temp{epoch}",
                            amount_datapoints_to_visu=1,
                            pic_format="png",
                            render=args.get("render_images", True),
                        )
        finally:
            writer.close()

        if self.best_model_params is not None:
            self.model.load_state_dict(self.best_model_params["state_dict"])
            self.opt.load_state_dict(self.best_model_params["optimizer"])
            log.info(f"Best model was found in epoch {self.best_model_params['epoch']}.")
            return self.best_model_params["loss"]
        else:
            log.warning("Training stopped before any model could be saved.")
            return float("inf")

    def run_epoch(self, dataloader: DataLoader, device: str):
        epoch_loss = 0.0
        epoch_metrics = {name: 0.0 for name in self.metrics}

        gc.collect()
        torch.cuda.empty_cache()

        # Helper to eliminate 4x duplicated forward/cropping logic
        def _forward_pass(x_batch, y_batch):
            pred = self.model(x_batch)
            req_h, req_w = pred.shape[2:]
            sh, sw = (y_batch.shape[2] - req_h) // 2, (y_batch.shape[3] - req_w) // 2
            reduced = y_batch[:, :, sh : sh + req_h, sw : sw + req_w]
            return pred, reduced, self.loss_func(pred, reduced)

        for _batch_idx, (x, y) in tqdm(
            enumerate(dataloader),
            "Processing batches",
            total=len(dataloader),
            unit="batch",
            **_tqdm_kwargs(dynamic_ncols=True, leave=False, mininterval=10),
        ):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.set_grad_enabled(self.model.training):
                if self.model.training:
                    self.opt.zero_grad(set_to_none=True)
                    y_pred, y_reduced, loss = _forward_pass(x, y)
                    loss.backward()
                    self.opt.step()
                else:
                    y_pred, y_reduced, loss = _forward_pass(x, y)

            epoch_loss += loss.item()

            with torch.no_grad():
                for name, metric in self.metrics.items():
                    epoch_metrics[name] += metric(y_pred, y_reduced).item()

        num_batches = len(dataloader)
        return epoch_loss / num_batches, {k: v / num_batches for k, v in epoch_metrics.items()}

    def save_metrics_separate_yaml(
        self, dataloaders: dict, destination: Path, device: str, all_metrics: dict, merge: bool = False
    ):
        """measurements.yaml: metrics per split; ``merge`` updates only these splits of an existing file (test run)."""
        metrics = {}
        self.model.eval()
        loss_funcs = get_eval_metrics(device)

        with torch.no_grad():
            for case, dataloader in dataloaders.items():
                # Enforce batch size 1 so L∞ / PAT / SSIM are per-sample then averaged.
                eval_loader = DataLoader(
                    dataloader.dataset,
                    batch_size=1,
                    shuffle=False,
                    num_workers=0,
                )
                norm = eval_loader.dataset.norm
                metrics[case] = {m: [] for m in EVAL_METRIC_NAMES}
                pat_loss = None

                for x, y in eval_loader:
                    x, y = x.to(device), y.to(device)
                    y_pred = self.model(x)

                    num_channels = y_pred.shape[1]

                    if pat_loss is None:
                        pat_loss = make_pat_loss(num_channels, device)
                        loss_funcs["PAT"] = pat_loss

                    req_h, req_w = y_pred.shape[2:]
                    h, w = y.shape[2:]
                    sh, sw = (h - req_h) // 2, (w - req_w) // 2
                    y_reduced = y[:, :, sh : sh + req_h, sw : sw + req_w]

                    metrics[case]["SSIM"].append(1.0 - loss_funcs["SSIM"](y_pred, y_reduced).item())

                    for b in range(y_pred.shape[0]):
                        norm.reverse(y_pred[b], data_type="Labels")
                        norm.reverse(y_reduced[b], data_type="Labels")

                    for m_name in CHANNELWISE_EVAL_NAMES:
                        c_vals = [
                            loss_funcs[m_name](y_pred[:, c : c + 1], y_reduced[:, c : c + 1]).item()
                            for c in range(num_channels)
                        ]
                        metrics[case][m_name].append(c_vals)

                    metrics[case]["PAT"].append(loss_funcs["PAT"](y_pred, y_reduced).item())

                for m_name in loss_funcs.keys():
                    if metrics[case][m_name]:
                        val_tensor = torch.tensor(metrics[case][m_name], dtype=torch.float32)
                        metrics[case][m_name] = val_tensor.mean(dim=0).tolist()

        path = destination / "measurements.yaml"
        if merge and path.is_file():
            previous = load_yaml(path) or {}
            all_metrics = {**previous, **all_metrics, "loss": {**previous.get("loss", {}), **metrics}}
        else:
            all_metrics["loss"] = metrics
        save_yaml(all_metrics, path)
