"""Minimal Gradio Web UI for testing videos and viewing Project 3 results."""

import sys
import time
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA

from src.dataset import (
    find_echonet_root,
    get_device,
    load_config,
    lookup_video_info,
    normalize_clip,
    read_video_frames,
    resolve_path,
    resolve_video_path,
    sample_clip_indices,
    sample_multi_clips,
)
from src.evaluate import load_trained_model


def list_test_samples(cfg, limit=40):
    """Return a short dropdown list of official TEST videos for one-click testing."""
    try:
        root = find_echonet_root(cfg["paths"]["data_root"])
        df = pd.read_csv(root / "FileList.csv")
        df = df[df["Split"].astype(str).str.upper() == "TEST"].head(limit)
        return [f"{Path(str(r['FileName'])).stem} (EF={float(r['EF']):.1f}%)" for _, r in df.iterrows()]
    except Exception:
        return []


def _load_probe_head(model_type, cfg, device):
    probe_path = resolve_path(cfg["paths"]["checkpoint_dir"]) / "ed_es_linear_probe.pt"
    if not probe_path.exists():
        return None
    ckpt = torch.load(probe_path, map_location=device, weights_only=False)
    state = ckpt.get("probes", {}).get(model_type)
    if state is None:
        return None
    layer = nn.Linear(int(ckpt.get("feature_dim", 128)), 2).to(device)
    layer.load_state_dict(state)
    layer.eval()
    return layer


@torch.no_grad()
def run_video_diagnostic(uploaded_file, sample_choice, clip_length):
    """Run Baseline Bi-LSTM vs Proposed Mamba on a single .avi video."""
    cfg = load_config()
    device = get_device()
    root = find_echonet_root(cfg["paths"]["data_root"])
    img_size = int(cfg["data"]["image_size"])
    clip_length = int(clip_length)

    if uploaded_file is not None:
        vpath = Path(uploaded_file.name if hasattr(uploaded_file, "name") else str(uploaded_file))
    elif sample_choice:
        stem = str(sample_choice).split(" ")[0].strip()
        vpath = resolve_video_path(root, stem)
    else:
        raise ValueError("Please upload an .avi file or choose a sample TEST video.")

    gt = lookup_video_info(vpath, data_root=root)
    frames = read_video_frames(vpath, image_size=img_size)
    indices = sample_clip_indices(len(frames), clip_length, random_start=False)
    clip_np = normalize_clip(frames[indices])
    clip_tensor = torch.from_numpy(clip_np).unsqueeze(0).unsqueeze(2).to(device)

    rng = np.random.default_rng(42)
    shuffled_tensor = clip_tensor[:, torch.from_numpy(rng.permutation(clip_length)).to(device)]
    multi_clips, _ = sample_multi_clips(vpath, clip_length=clip_length, image_size=img_size, num_clips=4)
    multi_clips = multi_clips.to(device)

    use_amp = device.type == "cuda"
    rows, pca_pts, probe_curves = [], {}, {}

    for mtype, title in [("bilstm", "Baseline Bi-LSTM"), ("mamba", "Proposed CardiacMamba")]:
        try:
            model = load_trained_model(mtype, cfg, device)
        except FileNotFoundError:
            rows.append({"Model": title, "Status": f"Missing checkpoints/{mtype}_best.pt"})
            continue

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.amp.autocast("cuda", enabled=use_amp):
            pred_ef, z, _ = model(clip_tensor, return_features=True)

        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        vram_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2) if device.type == "cuda" else 0.0

        with torch.amp.autocast("cuda", enabled=use_amp):
            shuf_ef = float(model(shuffled_tensor).float().item())
            clip_preds = model(multi_clips).float().cpu().numpy()

        pred_val = float(pred_ef.float().item())
        z_f = z.squeeze(0).float()
        zn = F.normalize(z_f, dim=-1)
        cos_sim = float((zn[:-1] * zn[1:]).sum(dim=-1).mean().item()) if z_f.shape[0] > 1 else float("nan")
        pca_pts[title] = PCA(n_components=2).fit_transform(z_f.cpu().numpy())

        probe = _load_probe_head(mtype, cfg, device)
        if probe is not None:
            probs = torch.softmax(probe(z_f.to(device)), dim=0).cpu().numpy()
            probe_curves[title] = {
                "ed": probs[:, 0],
                "es": probs[:, 1],
                "ed_idx": int(np.argmax(probs[:, 0])),
                "es_idx": int(np.argmax(probs[:, 1])),
            }

        gt_ef = gt["ef"]
        rows.append({
            "Model": title,
            "Pred EF (%)": round(pred_val, 2),
            "GT EF (%)": round(gt_ef, 2) if gt_ef is not None else "N/A",
            "Abs Error (%)": round(abs(pred_val - gt_ef), 2) if gt_ef is not None else "N/A",
            "Shuffled EF (%)": round(shuf_ef, 2),
            "Adj Cos Sim": round(cos_sim, 4),
            "4-Clip Std (%)": round(float(np.std(clip_preds)), 2),
            "Latency (ms)": round(ms, 2),
            "VRAM (MB)": round(vram_mb, 1),
        })

    # Plot 1: 2D PCA Cardiac Loop
    fig_pca, axes = plt.subplots(1, max(len(pca_pts), 1), figsize=(10, 4.0), dpi=140)
    if len(pca_pts) == 1:
        axes = [axes]
    for ax, (title, pts) in zip(axes, pca_pts.items()):
        sc = ax.scatter(pts[:, 0], pts[:, 1], c=np.arange(len(pts)), cmap="viridis", s=22, zorder=3)
        ax.plot(pts[:, 0], pts[:, 1], color="#666666", alpha=0.5, lw=1.0, zorder=2)
        ax.scatter(pts[0, 0], pts[0, 1], color="red", marker="^", s=60, label="t=0", zorder=4)
        ax.set_title(f"{title} — 2D PCA Loop")
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig_pca.colorbar(sc, ax=ax, label="Frame")
    if not pca_pts:
        axes[0].text(0.5, 0.5, "Train models first.", ha="center", va="center")
        axes[0].axis("off")
    plt.tight_layout()

    # Plot 2: ED / ES Keyframe Curve
    fig_probe, axes_p = plt.subplots(1, max(len(probe_curves), 1), figsize=(10, 3.8), dpi=140)
    if len(probe_curves) == 1:
        axes_p = [axes_p]
    if probe_curves:
        x_frames = indices + 1
        c0, c1 = int(indices[0]), int(indices[-1])
        for ax, (title, cdata) in zip(axes_p, probe_curves.items()):
            ax.plot(x_frames, cdata["ed"], color="#1f77b4", lw=2, label=f"P(ED) @ {indices[cdata['ed_idx']]}")
            ax.plot(x_frames, cdata["es"], color="#d62728", lw=2, label=f"P(ES) @ {indices[cdata['es_idx']]}")
            if gt["ed_frame"] is not None and c0 <= gt["ed_frame"] <= c1:
                ax.axvline(gt["ed_frame"] + 1, color="#1f77b4", ls="--", label=f"GT ED ({gt['ed_frame']})")
            if gt["es_frame"] is not None and c0 <= gt["es_frame"] <= c1:
                ax.axvline(gt["es_frame"] + 1, color="#d62728", ls="--", label=f"GT ES ({gt['es_frame']})")
            ax.set_title(f"{title} — ED/ES Detection")
            ax.set_xlabel("Frame Index")
            ax.set_ylabel("Probability")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
    else:
        axes_p[0].text(0.5, 0.5, "Run src/evaluate.py to train ED/ES probe.", ha="center", va="center")
        axes_p[0].axis("off")
    plt.tight_layout()

    gt_line = (
        f"**Video:** `{gt['stem']}.avi` | **Frames:** `{len(frames)}` | "
        f"**Split:** `{gt['split'] or 'Custom'}` | "
        f"**GT EF:** `{f'{gt['ef']:.2f}%' if gt['ef'] is not None else 'N/A'}` | "
        f"**GT ED/ES Frame:** `{gt['ed_frame']} / {gt['es_frame']}`"
    )
    return gt_line, pd.DataFrame(rows), fig_pca, fig_probe


def load_saved_report():
    """Load Project 3 comparison tables and saved evaluation plots."""
    cfg = load_config()
    res_dir = resolve_path(cfg["paths"]["results_dir"])
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])

    main_csv = res_dir / "main_comparison_table.csv"
    clip_csv = res_dir / "clip_scaling_table.csv"
    main_df = pd.read_csv(main_csv) if main_csv.exists() else pd.DataFrame([{"Info": "Run src/evaluate.py first"}])
    clip_df = pd.read_csv(clip_csv) if clip_csv.exists() else pd.DataFrame([{"Info": "Run src/evaluate.py first"}])

    figs = [
        str(fig_dir / name)
        for name in [
            "ef_scatter_comparison.png",
            "bland_altman_comparison.png",
            "pca_cardiac_cycle_loops.png",
            "shuffle_sensitivity_comparison.png",
            "clip_scaling_curves.png",
        ]
        if (fig_dir / name).exists()
    ]
    return main_df, clip_df, figs


def build_ui():
    cfg = load_config()
    samples = list_test_samples(cfg)
    init_main, init_clip, init_figs = load_saved_report()

    with gr.Blocks(title="CardiacMamba — Project 3 UI") as demo:
        gr.Markdown("# Mamba-Based Temporal Modeling of Cardiac Motion (Project 3)")

        with gr.Tab("1. Test Video (Bi-LSTM vs Proposed Mamba)"):
            with gr.Row():
                with gr.Column(scale=1):
                    picker = gr.File(label="Upload / Pick any .avi Video", file_types=[".avi"])
                    dropdown = gr.Dropdown(choices=samples, value=samples[0] if samples else None, label="Or Pick a Sample TEST Video")
                    clip_len = gr.Radio(choices=[8, 16, 32, 64, 128], value=64, label="Clip Length T")
                    btn = gr.Button("Run Test", variant="primary")
                with gr.Column(scale=2):
                    gt_md = gr.Markdown("Pick or upload a video and click **Run Test**.")
                    res_tbl = gr.Dataframe(label="Side-by-Side Comparison", interactive=False)
            with gr.Row():
                pca_plt = gr.Plot(label="2D PCA Periodicity Loop")
                probe_plt = gr.Plot(label="ED & ES Keyframe Probe")

            btn.click(run_video_diagnostic, [picker, dropdown, clip_len], [gt_md, res_tbl, pca_plt, probe_plt])

        with gr.Tab("2. Official Project 3 Results"):
            refresh = gr.Button("Refresh Tables & Figures")
            main_tbl = gr.Dataframe(value=init_main, label="Section 1.7 Main Comparison Table", interactive=False)
            clip_tbl = gr.Dataframe(value=init_clip, label="Clip-Length Scaling Table (T = 8..128)", interactive=False)
            gallery = gr.Gallery(value=init_figs, label="Project 3 Evaluation Plots", columns=2, height="auto")
            refresh.click(load_saved_report, [], [main_tbl, clip_tbl, gallery])

    return demo


if __name__ == "__main__":
    build_ui().launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
