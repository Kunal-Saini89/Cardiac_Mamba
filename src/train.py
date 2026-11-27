"""End-to-end training script for Baseline Bi-LSTM and Proposed CardiacMamba."""

import argparse
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import EchoNetDataset, get_device, load_config, resolve_path, set_seed
from src.models import CardiacEFModel


def compute_metrics(actual, predicted):
    """Compute all EF regression and Bland-Altman metrics required by Project 3."""
    y = np.asarray(actual, dtype=np.float64)
    p = np.asarray(predicted, dtype=np.float64)
    mse = float(mean_squared_error(y, p))
    diff = p - y

    if len(y) > 1 and np.std(y) > 0 and np.std(p) > 0:
        r_val = float(pearsonr(y, p).statistic)
        rho_val = float(spearmanr(y, p).statistic)
    else:
        r_val = float("nan")
        rho_val = float("nan")

    bias = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if len(y) > 1 else 0.0

    return {
        "MAE": float(mean_absolute_error(y, p)),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y, p)) if len(y) > 1 else float("nan"),
        "MAPE": float(np.mean(np.abs(diff / np.maximum(np.abs(y), 1e-6))) * 100.0),
        "Pearson_r": r_val,
        "Spearman_rho": rho_val,
        "Bland_Altman_bias": bias,
        "Bland_Altman_lower_95": bias - 1.96 * sd,
        "Bland_Altman_upper_95": bias + 1.96 * sd,
    }


def run_epoch(model, loader, criterion, optimizer, scaler, device):
    """Run one training or validation pass over a DataLoader."""
    is_train = optimizer is not None
    model.train(is_train)
    use_amp = device.type == "cuda"

    total_loss = 0.0
    total_count = 0
    y_true, y_pred = [], []

    for batch in tqdm(loader, leave=False, desc="Train" if is_train else "Val"):
        video = batch["video"].to(device, non_blocking=True)
        ef = batch["ef"].to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(video)
                loss = criterion(pred, ef)

            if is_train:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()

        n = ef.shape[0]
        total_loss += float(loss.item()) * n
        total_count += n
        y_true.extend(ef.detach().cpu().numpy().tolist())
        y_pred.extend(pred.detach().float().cpu().numpy().tolist())

    return total_loss / max(total_count, 1), compute_metrics(y_true, y_pred)


def train_one_model(model_type, cfg, smoke_test=False):
    """Train one model ('bilstm' or 'mamba') and save its best validation checkpoint."""
    set_seed(int(cfg["seed"]))
    device = get_device()

    dcfg, tcfg, pcfg = cfg["data"], cfg["training"], cfg["paths"]
    clip_length = 16 if smoke_test else int(dcfg["clip_length"])
    batch_size = 8 if smoke_test else int(tcfg["batch_size"])
    epochs = 1 if smoke_test else int(tcfg["epochs"])
    num_workers = 0 if smoke_test else int(dcfg["num_workers"])
    limit_train = 64 if smoke_test else int(dcfg.get("limit_train", 0))
    limit_val = 32 if smoke_test else int(dcfg.get("limit_val", 0))

    train_set = EchoNetDataset(pcfg["data_root"], "TRAIN", clip_length, int(dcfg["image_size"]), augment=True, limit=limit_train)
    val_set = EchoNetDataset(pcfg["data_root"], "VAL", clip_length, int(dcfg["image_size"]), augment=False, limit=limit_val)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        drop_last=(len(train_set) > batch_size),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    model = CardiacEFModel(model_type=model_type, cfg=cfg, pretrained_encoder=True).to(device)
    total_params, temporal_params = model.count_params()

    # Use smaller LR for pretrained ResNet backbone and full LR for temporal + EF head.
    lr = float(tcfg["lr"])
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.backbone.parameters(), "lr": lr * 0.2},
            {"params": model.encoder.proj.parameters(), "lr": lr},
            {"params": model.temporal.parameters(), "lr": lr},
            {"params": model.pooling.parameters(), "lr": lr},
            {"params": model.head.parameters(), "lr": lr},
        ],
        weight_decay=float(tcfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = nn.SmoothL1Loss(beta=1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    ckpt_dir = resolve_path(pcfg["checkpoint_dir"])
    res_dir = resolve_path(pcfg["results_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{model_type}_best.pt"

    print("\n====================================================")
    print(f"Model: {model_type.upper()} | Device: {device} | T={clip_length} | Epochs={epochs}")
    print(f"Train/Val: {len(train_set)}/{len(val_set)} | Params: {total_params:,} (Temporal: {temporal_params:,})")
    print("====================================================")

    best_mae = float("inf")
    history = []

    for epoch in range(1, epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        train_loss, train_m = run_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_loss, val_m = run_epoch(model, val_loader, criterion, None, scaler, device)
        scheduler.step()

        sec = time.perf_counter() - t0
        vram_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2) if device.type == "cuda" else 0.0

        row = {
            "model": model_type,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_MAE": train_m["MAE"],
            "val_MAE": val_m["MAE"],
            "val_RMSE": val_m["RMSE"],
            "val_R2": val_m["R2"],
            "epoch_time_s": sec,
            "peak_vram_MB": vram_mb,
        }
        history.append(row)
        print(
            f"[{model_type.upper()}] Epoch {epoch:02d}/{epochs:02d} | "
            f"Train MAE: {train_m['MAE']:.3f} | Val MAE: {val_m['MAE']:.3f} | "
            f"Val R2: {val_m['R2']:.3f} | {sec:.1f}s | {vram_mb:.0f} MB"
        )

        if val_m["MAE"] < best_mae:
            best_mae = val_m["MAE"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_type": model_type,
                    "epoch": epoch,
                    "val_MAE": val_m["MAE"],
                    "val_R2": val_m["R2"],
                    "clip_length": clip_length,
                    "config": cfg,
                },
                ckpt_path,
            )

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(res_dir / f"{model_type}_history.csv", index=False)
    print(f"Saved best {model_type} checkpoint -> {ckpt_path} (Val MAE={best_mae:.3f})")
    return hist_df


def main():
    parser = argparse.ArgumentParser(description="Train Bi-LSTM baseline and Proposed Mamba.")
    parser.add_argument("--config", default="configs/default_config.yaml")
    parser.add_argument("--model", default="all", choices=["all", "bilstm", "mamba"])
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    models_to_run = ["bilstm", "mamba"] if args.model == "all" else [args.model]
    for m in models_to_run:
        train_one_model(m, cfg, smoke_test=args.smoke_test)


if __name__ == "__main__":
    main()
