"""Full Project 3 evaluation: Section 1.7 metrics, ED/ES probe, PCA, shuffle test, scaling, and plots."""

import argparse
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.dataset import (
    EchoNetDataset,
    find_echonet_root,
    get_device,
    load_config,
    normalize_clip,
    parse_volume_tracings,
    read_video_frames,
    resolve_path,
    resolve_video_path,
    sample_multi_clips,
    set_seed,
)
from src.models import CardiacEFModel
from src.train import compute_metrics


def load_trained_model(model_type, cfg, device):
    """Load a saved checkpoint for evaluation or inference."""
    ckpt_path = resolve_path(cfg["paths"]["checkpoint_dir"]) / f"{model_type}_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}. Run src/train.py first.")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = CardiacEFModel(model_type=model_type, cfg=ckpt.get("config", cfg), pretrained_encoder=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


@torch.no_grad()
def predict_split(model, loader, device, shuffle_frames=False):
    """Run inference over a test loader and measure accuracy, latency, VRAM, and smoothness."""
    y_true, y_pred, names, cos_list = [], [], [], []
    infer_sec = 0.0
    use_amp = device.type == "cuda"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for batch in tqdm(loader, leave=False, desc="Shuffled" if shuffle_frames else "Test"):
        x = batch["video"].to(device, non_blocking=True)
        if shuffle_frames:
            # Break temporal order to verify the model truly uses cardiac motion.
            for i in range(x.shape[0]):
                perm = torch.randperm(x.shape[1], device=device)
                x[i] = x[i, perm]

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.amp.autocast("cuda", enabled=use_amp):
            pred, z, _ = model(x, return_features=True)

        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_sec += time.perf_counter() - t0

        if not shuffle_frames and z.shape[1] > 1:
            zn = F.normalize(z.float(), dim=-1)
            cos_sim = (zn[:, :-1] * zn[:, 1:]).sum(dim=-1).mean(dim=1)
            cos_list.extend(cos_sim.cpu().numpy().tolist())

        y_true.extend(batch["ef"].numpy().tolist())
        y_pred.extend(pred.float().cpu().numpy().tolist())
        names.extend(batch["filename"])

    peak_vram = torch.cuda.max_memory_allocated() / (1024.0 ** 2) if device.type == "cuda" else 0.0
    n_vid = max(len(y_true), 1)

    return {
        "targets": np.asarray(y_true),
        "preds": np.asarray(y_pred),
        "names": names,
        "ms_per_video": (infer_sec / n_vid) * 1000.0,
        "fps": n_vid / max(infer_sec, 1e-6),
        "peak_vram_MB": peak_vram,
        "cosine_sim": float(np.mean(cos_list)) if cos_list else float("nan"),
    }


@torch.no_grad()
def measure_clip_stability(model, test_set, clip_length, image_size, device, max_videos=200):
    """Measure std-dev of EF predicted across 4 overlapping clips of the same video."""
    n = min(len(test_set.table), max_videos)
    stds = []
    use_amp = device.type == "cuda"

    for i in tqdm(range(n), leave=False, desc=f"{model.model_type} stability"):
        filename = str(test_set.table.iloc[i]["FileName"]).strip()
        vpath = resolve_video_path(test_set.root, filename)
        clips, _ = sample_multi_clips(vpath, clip_length=clip_length, image_size=image_size, num_clips=4)
        clips = clips.to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            preds = model(clips).float().cpu().numpy()
        stds.append(float(np.std(preds)))
    return float(np.mean(stds)) if stds else float("nan")


@torch.no_grad()
def _extract_probe_features(model, data_root, trace_df, clip_length, image_size, device):
    """Freeze model and extract Z_{1:T} along with true ED and ES positions inside the clip."""
    feats, ed_pos_list, es_pos_list = [], [], []
    use_amp = device.type == "cuda"

    for _, row in tqdm(trace_df.iterrows(), total=len(trace_df), leave=False, desc="Probe Z_t"):
        vpath = resolve_video_path(data_root, row["stem"])
        frames = read_video_frames(vpath, image_size=image_size)
        n = len(frames)
        ed_f, es_f = int(row["ed_frame"]), int(row["es_frame"])
        if ed_f >= n or es_f >= n:
            continue

        lo, hi = min(ed_f, es_f), max(ed_f, es_f)
        if n >= clip_length:
            start = max(0, min((lo + hi) // 2 - clip_length // 2, n - clip_length))
            start = max(hi - clip_length + 1, min(start, lo))
            start = max(0, min(start, n - clip_length))
            idx = np.arange(start, start + clip_length, dtype=np.int64)
            ed_pos, es_pos = ed_f - start, es_f - start
        else:
            idx = np.concatenate([np.arange(n), np.full(clip_length - n, n - 1)])
            ed_pos, es_pos = ed_f, es_f

        clip = torch.from_numpy(normalize_clip(frames[idx])).unsqueeze(0).unsqueeze(2).to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            _, z, _ = model(clip, return_features=True)

        feats.append(z.squeeze(0).float().cpu())
        ed_pos_list.append(ed_pos)
        es_pos_list.append(es_pos)

    return torch.stack(feats), torch.tensor(ed_pos_list), torch.tensor(es_pos_list)


def run_ed_es_probe(models, cfg, device, smoke_test=False):
    """Freeze temporal models and train a linear classifier on Z_t to detect ED and ES frames."""
    dcfg, tcfg, pcfg = cfg["data"], cfg["training"], cfg["paths"]
    clip_length = 32 if smoke_test else int(dcfg["clip_length"])
    image_size = int(dcfg["image_size"])
    epochs = 3 if smoke_test else int(tcfg.get("probe_epochs", 10))
    lr = float(tcfg.get("probe_lr", 0.005))
    dim = int(cfg["model"]["feature_dim"])

    root = find_echonet_root(pcfg["data_root"])
    filelist = pd.read_csv(root / "FileList.csv")
    filelist["stem"] = filelist["FileName"].astype(str).str.strip().apply(lambda s: Path(s).stem)
    train_stems = set(filelist[filelist["Split"].str.upper() == "TRAIN"]["stem"])
    test_stems = set(filelist[filelist["Split"].str.upper() == "TEST"]["stem"])

    traces = parse_volume_tracings(root)
    traces = traces[(traces["ed_frame"] - traces["es_frame"]).abs() < clip_length].reset_index(drop=True)

    train_tr = traces[traces["stem"].isin(train_stems)].head(40 if smoke_test else 1500)
    test_tr = traces[traces["stem"].isin(test_stems)].head(20 if smoke_test else 1280)

    probe_weights = {}
    probe_results = {}

    for mtype, model in models.items():
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()

        z_tr, ed_tr, es_tr = _extract_probe_features(model, root, train_tr, clip_length, image_size, device)
        z_te, ed_te, es_te = _extract_probe_features(model, root, test_tr, clip_length, image_size, device)

        # Pure linear layer on frozen Z_t -> [ED score, ES score] per frame
        probe = nn.Linear(dim, 2).to(device)
        opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(z_tr, ed_tr, es_tr), batch_size=64, shuffle=True)

        probe.train()
        for _ in range(epochs):
            for zb, edb, esb in loader:
                logits = probe(zb.to(device))
                loss = 0.5 * (
                    F.cross_entropy(logits[:, :, 0], edb.to(device))
                    + F.cross_entropy(logits[:, :, 1], esb.to(device))
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        probe.eval()
        with torch.no_grad():
            logits = probe(z_te.to(device)).cpu()
            ed_err = (logits[:, :, 0].argmax(dim=1) - ed_te).abs().float().mean().item()
            es_err = (logits[:, :, 1].argmax(dim=1) - es_te).abs().float().mean().item()

        probe_weights[mtype] = probe.cpu().state_dict()
        probe_results[mtype] = {"ed_frame_error": ed_err, "es_frame_error": es_err}
        print(f"[PROBE {mtype.upper()}] ED Error: {ed_err:.2f} frames | ES Error: {es_err:.2f} frames")

    ckpt_dir = resolve_path(pcfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"probes": probe_weights, "feature_dim": dim}, ckpt_dir / "ed_es_linear_probe.pt")
    return probe_results


def benchmark_train_epoch_sec(model_type, cfg, clip_length, batch_size, device, n_train):
    """Estimate training time per epoch at clip length T using 3 timed GPU steps."""
    model = CardiacEFModel(model_type, cfg, pretrained_encoder=False).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    sz = int(cfg["data"]["image_size"])
    x = torch.randn(batch_size, clip_length, 1, sz, sz, device=device)
    y = torch.full((batch_size,), 55.0, device=device)

    for step in range(5):
        if step == 2:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            loss = F.smooth_l1_loss(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    if device.type == "cuda":
        torch.cuda.synchronize()
    step_sec = (time.perf_counter() - t0) / 3.0
    del model, opt, scaler, x, y
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return step_sec * max(n_train // batch_size, 1)


def make_plots(predictions, models, test_set, main_df, clip_df, device, fig_dir):
    """Generate the Project 3 plots: Scatter, Bland-Altman, PCA Loops, Shuffle, and Clip Scaling."""
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Scatter & Bland-Altman
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), dpi=160)
    for ax, (mtype, res) in zip(axes, predictions.items()):
        y, p = res["targets"], res["preds"]
        m = compute_metrics(y, p)
        ax.scatter(y, p, alpha=0.35, s=14, color="#1f77b4" if mtype == "bilstm" else "#d62728")
        lo, hi = min(float(y.min()), float(p.min()), 10.0), max(float(y.max()), float(p.max()), 85.0)
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.2)
        ax.set_title(f"{mtype.upper()} | MAE={m['MAE']:.2f}, R²={m['R2']:.3f}, r={m['Pearson_r']:.3f}")
        ax.set_xlabel("Actual EF (%)")
        ax.set_ylabel("Predicted EF (%)")
        ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(fig_dir / "ef_scatter_comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=160)
    for ax, (mtype, res) in zip(axes, predictions.items()):
        y, p = res["targets"], res["preds"]
        mean_ef, diff = 0.5 * (y + p), p - y
        bias = float(np.mean(diff))
        sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
        ax.scatter(mean_ef, diff, alpha=0.35, s=14, color="#1f77b4" if mtype == "bilstm" else "#d62728")
        ax.axhline(bias, color="black", lw=1.2, label=f"Bias {bias:+.2f}")
        ax.axhline(bias + 1.96 * sd, color="gray", ls="--", label=f"+1.96 SD {bias + 1.96*sd:+.2f}")
        ax.axhline(bias - 1.96 * sd, color="gray", ls="--", label=f"-1.96 SD {bias - 1.96*sd:+.2f}")
        ax.set_title(f"{mtype.upper()} Bland-Altman")
        ax.set_xlabel("Mean EF (%)")
        ax.set_ylabel("Predicted - Actual EF (%)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "bland_altman_comparison.png", dpi=160)
    plt.close(fig)

    # 2. 2D PCA Periodicity Loops (Normal EF > 60% vs Weak EF < 30%)
    ef_col = test_set.table["EF"].astype(float)
    hi_idx = ef_col[ef_col > 60.0].index.tolist() or [int(ef_col.idxmax())]
    lo_idx = ef_col[ef_col < 30.0].index.tolist() or [int(ef_col.idxmin())]
    examples = [("Healthy (EF > 60%)", test_set[hi_idx[0]]), ("Weak (EF < 30%)", test_set[lo_idx[0]])]

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), dpi=160)
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for r, (label, item) in enumerate(examples):
            clip = item["video"].unsqueeze(0).to(device)
            gt_ef = float(item["ef"].item())
            for c, mtype in enumerate(["bilstm", "mamba"]):
                ax = axes[r, c]
                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred_ef, z, _ = models[mtype](clip, return_features=True)
                pts = PCA(n_components=2).fit_transform(z.squeeze(0).float().cpu().numpy())
                sc = ax.scatter(pts[:, 0], pts[:, 1], c=np.arange(len(pts)), cmap="viridis", s=24, zorder=3)
                ax.plot(pts[:, 0], pts[:, 1], color="#666666", alpha=0.5, lw=1.0, zorder=2)
                ax.scatter(pts[0, 0], pts[0, 1], color="red", marker="^", s=60, label="t=0", zorder=4)
                ax.set_title(f"{mtype.upper()} | {label}\nGT={gt_ef:.1f}% | Pred={float(pred_ef.item()):.1f}%")
                ax.set_xlabel("PC 1")
                ax.set_ylabel("PC 2")
                ax.grid(alpha=0.25)
                ax.legend(fontsize=8)
                fig.colorbar(sc, ax=ax, label="Frame")
    plt.tight_layout()
    plt.savefig(fig_dir / "pca_cardiac_cycle_loops.png", dpi=160)
    plt.close(fig)

    # 3. Frame-Order Shuffle Sensitivity
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=160)
    x = np.arange(len(main_df))
    ax.bar(x - 0.17, main_df["MAE"], width=0.34, label="Ordered Frames", color="#2ca02c")
    ax.bar(x + 0.17, main_df["shuffled_MAE"], width=0.34, label="Shuffled Frames", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in main_df["model"]])
    ax.set_ylabel("Test MAE (% EF)")
    ax.set_title("Frame-Order Test (Shuffling Must Degrade Accuracy)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "shuffle_sensitivity_comparison.png", dpi=160)
    plt.close(fig)

    # 4. Clip-Length Scaling Curves
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=160)
    for mtype, color, marker in [("bilstm", "#1f77b4", "o"), ("mamba", "#d62728", "s")]:
        sub = clip_df[clip_df["model"] == mtype].sort_values("clip_length")
        axes[0].plot(sub["clip_length"], sub["MAE"], marker=marker, color=color, lw=2, label=mtype.upper())
        axes[1].plot(sub["clip_length"], sub["inference_ms_per_video"], marker=marker, color=color, lw=2, label=mtype.upper())
        axes[2].plot(sub["clip_length"], sub["peak_GPU_memory_MB"], marker=marker, color=color, lw=2, label=mtype.upper())
    axes[0].set_title("MAE vs Clip Length T")
    axes[0].set_ylabel("MAE (% EF)")
    axes[1].set_title("Inference Speed vs T")
    axes[1].set_ylabel("ms / video")
    axes[2].set_title("Peak VRAM vs T")
    axes[2].set_ylabel("VRAM (MB)")
    for ax in axes:
        ax.set_xlabel("Clip Length T")
        ax.set_xticks(sorted(clip_df["clip_length"].unique()))
        ax.grid(alpha=0.25)
        ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "clip_scaling_curves.png", dpi=160)
    plt.close(fig)


def evaluate_all(cfg, smoke_test=False):
    """Run all Project 3 evaluations and export tables + figures."""
    set_seed(int(cfg["seed"]))
    device = get_device()
    dcfg, tcfg, pcfg = cfg["data"], cfg["training"], cfg["paths"]

    res_dir = resolve_path(pcfg["results_dir"])
    fig_dir = resolve_path(pcfg["figures_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    clip_length = 16 if smoke_test else int(dcfg["clip_length"])
    image_size = int(dcfg["image_size"])
    batch_size = 8 if smoke_test else min(int(tcfg["batch_size"]), 16)
    num_workers = 0 if smoke_test else int(dcfg["num_workers"])
    limit_test = 32 if smoke_test else int(dcfg.get("limit_test", 0))

    models = {m: load_trained_model(m, cfg, device) for m in ["bilstm", "mamba"]}
    probe_scores = run_ed_es_probe(models, cfg, device, smoke_test=smoke_test)

    test_set = EchoNetDataset(pcfg["data_root"], "TEST", clip_length, image_size, augment=False, limit=limit_test)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    main_rows, predictions = [], {}
    print("\n====================================================")
    print(f"Evaluating Official TEST Split (n={len(test_set)}, T={clip_length})")
    print("====================================================")

    for mtype, model in models.items():
        total_p, temp_p = model.count_params()
        ordered = predict_split(model, test_loader, device, shuffle_frames=False)
        shuffled = predict_split(model, test_loader, device, shuffle_frames=True)
        stab_std = measure_clip_stability(model, test_set, clip_length, image_size, device, max_videos=12 if smoke_test else 200)

        m_ord = compute_metrics(ordered["targets"], ordered["preds"])
        m_shuf = compute_metrics(shuffled["targets"], shuffled["preds"])

        row = {
            "model": mtype,
            "n_test": len(test_set),
            "parameters": total_p,
            "temporal_parameters": temp_p,
            **m_ord,
            "ed_frame_error": probe_scores[mtype]["ed_frame_error"],
            "es_frame_error": probe_scores[mtype]["es_frame_error"],
            "frame_cosine_similarity": ordered["cosine_sim"],
            "prediction_stability_std": stab_std,
            "shuffled_MAE": m_shuf["MAE"],
            "shuffled_R2": m_shuf["R2"],
            "shuffle_MAE_drop": m_shuf["MAE"] - m_ord["MAE"],
            "inference_ms_per_video": ordered["ms_per_video"],
            "inference_FPS": ordered["fps"],
            "peak_GPU_memory_MB": ordered["peak_vram_MB"],
        }
        main_rows.append(row)
        predictions[mtype] = ordered
        print(
            f"[{mtype.upper()}] MAE={row['MAE']:.3f} | RMSE={row['RMSE']:.3f} | R2={row['R2']:.3f} | "
            f"r={row['Pearson_r']:.3f} | Shuf MAE={row['shuffled_MAE']:.3f} | "
            f"ED/ES Err={row['ed_frame_error']:.2f}/{row['es_frame_error']:.2f}"
        )

    main_df = pd.DataFrame(main_rows)
    main_df.to_csv(res_dir / "main_comparison_table.csv", index=False)

    # Clip-length scaling study: T in {8, 16, 32, 64, 128}
    lengths = [8, 16, 32] if smoke_test else [int(t) for t in dcfg["clip_lengths_eval"]]
    scaling_rows = []
    n_train_ref = 64 if smoke_test else 7465

    for mtype, model in models.items():
        total_p, _ = model.count_params()
        for t_len in lengths:
            bs = 4 if t_len >= 128 else batch_size
            ds_t = EchoNetDataset(pcfg["data_root"], "TEST", t_len, image_size, augment=False, limit=limit_test)
            loader_t = DataLoader(ds_t, batch_size=bs, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
            res_t = predict_split(model, loader_t, device, shuffle_frames=False)
            m_t = compute_metrics(res_t["targets"], res_t["preds"])
            est_epoch_s = benchmark_train_epoch_sec(mtype, cfg, t_len, min(bs, 8), device, n_train_ref)

            scaling_rows.append({
                "model": mtype,
                "clip_length": t_len,
                "MAE": m_t["MAE"],
                "RMSE": m_t["RMSE"],
                "R2": m_t["R2"],
                "Pearson_r": m_t["Pearson_r"],
                "parameters": total_p,
                "est_train_epoch_s": est_epoch_s,
                "inference_ms_per_video": res_t["ms_per_video"],
                "inference_FPS": res_t["fps"],
                "peak_GPU_memory_MB": res_t["peak_vram_MB"],
            })

    clip_df = pd.DataFrame(scaling_rows)
    clip_df.to_csv(res_dir / "clip_scaling_table.csv", index=False)
    make_plots(predictions, models, test_set, main_df, clip_df, device, fig_dir)

    print(f"\nSaved: {res_dir / 'main_comparison_table.csv'}")
    print(f"Saved: {res_dir / 'clip_scaling_table.csv'}")
    print(f"Plots: {fig_dir}")
    return main_df, clip_df


def main():
    parser = argparse.ArgumentParser(description="Run full Project 3 evaluation.")
    parser.add_argument("--config", default="configs/default_config.yaml")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    evaluate_all(load_config(args.config), smoke_test=args.smoke_test)


if __name__ == "__main__":
    main()
