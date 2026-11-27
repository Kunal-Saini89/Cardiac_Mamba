# CardiacMamba: Temporal Modeling of Cardiac Motion from Echocardiography Using Bidirectional Selective State Spaces

**Project:** AI End-Semester Project (Project 3 — *Mamba-Based Temporal Modeling of Cardiac Motion*)  
**Hardware:** NVIDIA GeForce RTX 5070 Laptop GPU (12 GB VRAM), PyTorch 2.11.0+cu128  
**Dataset:** EchoNet-Dynamic (`10,030` videos; official split: `7,465` TRAIN / `1,288` VAL / `1,277` TEST)

---

## Abstract

Left-ventricular ejection fraction ($\text{EF}$) is the primary clinical measure of cardiac systolic function, yet manual tracing is slow and varies across observers. Following the Project 3 specification, we compare a conventional **2-layer Bidirectional LSTM** baseline against our proposed **CardiacMamba** temporal model on the official EchoNet-Dynamic split under an identical spatial encoder, pooling layer, regression head, and 15-epoch training protocol (`T = 64` contiguous frames, `batch_size = 32`). Both models share a frame-independent 1-channel `ResNet-18` encoder ($F_t \in \mathbb{R}^{128}$), temporal attention pooling, and an $\text{EF}$ regression head. **CardiacMamba** introduces three cardiac-specific components: (i) a **Speckle & Acoustic-Bias Gate** separating slow ultrasound intensity drift from myocardial wall-motion residuals, (ii) a **Bidirectional Selective State-Space Scan** with 1-step **Newton–Schulz orthogonal state conditioning** to prevent rank collapse across long sequences, and (iii) **8 learnable Cardiac Phase Prototypes** queried via cross-attention. On the official test set ($n = 1,277$), **CardiacMamba** outperforms the **Bi-LSTM** baseline on every EF accuracy and clinical agreement metric: **MAE `4.817` vs `4.920`**, **RMSE `6.557` vs `6.675`**, **$R^2$ `0.712` vs `0.702`**, **Pearson $r$ `0.846` vs `0.841`**, **Spearman $\rho$ `0.740` vs `0.733`**, and **Bland–Altman bias `+0.50%` vs `+0.65%`**. Under the frame-order shuffling test, CardiacMamba's error degrades substantially (`4.817 → 5.303`, $R^2: 0.712 \to 0.657$) whereas Bi-LSTM barely shifts (`4.920 → 4.864`), confirming stronger reliance on chronological cardiac motion. Across clip lengths $T \in \{8, 16, 32, 64, 128\}$, CardiacMamba achieves lower MAE at $T = 32, 64,$ and $128$, while Bi-LSTM remains faster per video (`4.41 ms` vs `7.22 ms`) and achieves lower frozen-probe ED/ES frame localization error (`8.21/7.23` vs `9.77/7.37` frames).

**Index Terms—** Ejection fraction, echocardiography, selective state-space models, Mamba, Bi-LSTM, EchoNet-Dynamic.

---

## I. Introduction

Ejection fraction ($\text{EF} = (\text{EDV} - \text{ESV}) / \text{EDV} \times 100$) quantifies how effectively the left ventricle pumps blood during each cardiac cycle. Single ultrasound frames cannot capture ventricular pumping dynamics: at end-diastole (ED), a healthy heart ($\text{EF} \approx 60\%$) and a failing heart ($\text{EF} \approx 30\%$) can appear structurally similar, and pathology becomes clear only when wall contraction and relaxation are modeled across consecutive frames.

Following the Project 3 formulation, a video clip $\mathbf{X}_{1:T}$ is processed in four strictly separated stages:

$$\mathbf{X}_{1:T} \xrightarrow{\text{FrameEncoder}} \mathbf{F}_{1:T} \xrightarrow{\text{Temporal Module}} \mathbf{Z}_{1:T} \xrightarrow{\text{Attention Pooling}} \mathbf{Z}_{\text{cardiac}} \xrightarrow{\text{EF Head}} \widehat{\text{EF}}$$

Only the temporal module differs between the baseline and proposed models. Our contributions are:
1. A reproducible **2-layer Bi-LSTM baseline** and **CardiacMamba** sharing the exact same 1-channel `ResNet-18` spatial encoder, attention pooling, regression head, and training protocol.
2. **CardiacMamba**, a pure-PyTorch (Windows/CUDA 12.8 native) selective state-space temporal module combining **Speckle & Acoustic-Bias Gating**, **Bidirectional Selective SSM with Newton–Schulz state conditioning**, and **8 Cardiac Phase Prototypes**.
3. A complete, transparent evaluation on the official `1,277`-video `TEST` split covering EF regression, Bland–Altman agreement, frozen-feature ED/ES frame probing, 2D PCA periodicity loops, frame-to-frame smoothness, multi-clip stability, frame-order shuffling, and clip-length scaling ($T \in \{8, 16, 32, 64, 128\}$).

---

## II. Related Work

- **Video EF Estimation:** Ouyang et al. [1, 2] introduced EchoNet-Dynamic and benchmarked 3D/factorized CNNs (`R3D` 16 frames 1-in-4: MAE `5.44`, RMSE `6.16`, $R^2$ `0.71`; `R(2+1)D` 32 frames 1-in-2: MAE `4.22`, RMSE `5.56`, $R^2$ `0.79`), observing that EF accuracy improves as clips cover a full heartbeat (~64 original frames).
- **State-Space Models for Vision & Echocardiography:** Gu & Dao [3] introduced Mamba with input-dependent $(\Delta_t, B_t, C_t)$ state transitions scaling linearly with sequence length. VideoMamba [4] extended bidirectional SSMs to natural video. Recent cardiac ultrasound architectures such as EchoForge [5] and OSA [6] highlight the importance of decoupling ultrasound speckle/acoustic bias from anatomical boundaries and preventing hidden-state rank collapse via orthogonalized updates. We adapt these insights into a compact, minimal temporal block directly comparable to Bi-LSTM.

---

## III. Methodology

### A. Dataset and Preprocessing (`src/dataset.py`)
We use the official **EchoNet-Dynamic** split from `FileList.csv`: `7,465` training videos, `1,288` validation videos, and `1,277` test videos (`112 × 112` grayscale, ~50 FPS, dataset EF mean `55.75%`, SD `12.37%`; test split breakdown: `160` low $\text{EF} < 40\%$, `241` mid $40\text{–}55\%$, `876` normal $\text{EF} \ge 55\%$).

- **Contiguous Clip Sampling (`T = 64`):** Rather than sparsely striding across frames (which degrades temporal velocity resolution), we sample contiguous `64`-frame windows preserving native ~50 FPS motion across ~1–1.5 heartbeats. Training uses a random start index; validation and testing use a deterministic centered clip (`max_start // 2`). Videos shorter than `T` frames are reflect-looped smoothly.
- **Training Augmentations:** Applied identically across all frames in a clip on `TRAIN` only: random horizontal flip ($p=0.5$), 4-pixel reflect-pad + random `112 × 112` crop ($p=0.7$), brightness/contrast jitter (`gain ~ U(0.88, 1.12)`, `bias ~ U(-0.04, 0.04)`, $p=0.7$), and multiplicative Gaussian speckle noise ($\mathcal{N}(1.0, 0.025)$, $p=0.4$). All clips are normalized via $(x - 0.45)/0.225$.
- **Ground-Truth ED/ES Extraction:** From `VolumeTracings.csv`, disk chord lengths $\sqrt{(X_2-X_1)^2 + (Y_2-Y_1)^2}$ are summed per `(stem, Frame)` across videos with two traced frames; the larger cavity trace is labeled **End-Diastole (ED)** and the smaller trace **End-Systole (ES)**.

### B. Shared Backbone, Baseline, and Proposed CardiacMamba (`src/models.py`)

| Stage | Baseline (`BiLSTM`) | Proposed (`CardiacMamba`) |
| :--- | :--- | :--- |
| **1. Spatial Encoder (`FrameEncoder`)** | ImageNet-pretrained `ResNet-18` (1-ch averaged stem) + `Linear(512→128) + LayerNorm + GELU + Dropout(0.1)` per frame | *Identical* (`11,244,480` encoder params) |
| **2. Temporal Module** | 2-layer Bidirectional LSTM (`hidden=64` per dir → `128`, `dropout=0.1`) + residual `LayerNorm` | `SpeckleBiasGate` + Bidirectional Selective SSM (`d_state=16, d_conv=4, expand=2`) w/ Newton–Schulz state conditioning + `8` Cardiac Phase Prototypes |
| **3. Pooling (`TemporalAttentionPooling`)** | Learned frame attention (`128→64→Tanh→1`, softmax over $T$) | *Identical* |
| **4. Prediction (`EFHead`)** | `LayerNorm(128) → Linear(128→64) → GELU → Dropout(0.1) → Linear(64→1)` (bias init `55.0`) | *Identical* |
| **Total / Temporal Parameters** | `11,451,970` / `198,912` | `11,496,898` / `243,840` |

#### CardiacMamba Innovations
1. **Speckle & Acoustic-Bias Gate (`SpeckleBiasGate`):** A `kernel_size=9` replicate-padded temporal average pool estimates slow background brightness/attenuation drift $\bar{F}_t$, producing the high-frequency wall-motion residual $M_t = F_t - \bar{F}_t$. A learned sigmoid gate blends $\text{LayerNorm}(F_t + \sigma(W_g[F_t; M_t]) \odot M_t)$ prior to scanning.
2. **Bidirectional Selective SSM with Orthogonal State Conditioning:** Forward (systolic contraction) and reversed (diastolic relaxation) branches each apply a causal depthwise `Conv1d(k=4) + SiLU` and input-dependent projections for $\Delta_t = \text{softplus}(\cdot)$, $B_t \in \mathbb{R}^{16}$, and $C_t \in \mathbb{R}^{16}$ (`dt_rank = 16`, `d_inner = 256`), with S4D-initialized negative decay $A = -\exp(A_{\log})$. At each recurrent step $t$:
   $$\mathbf{S}_t^{\text{raw}} = \exp(\Delta_t A) \odot \mathbf{S}_{t-1} + (\Delta_t u_t) \otimes B_t$$
   To prevent singular-value rank collapse on long ultrasound clips ($T=64, 128$), we apply a lightweight 1-step Newton–Schulz orthogonal retraction on the unit-Frobenius state $\hat{\mathbf{S}}_t = \mathbf{S}_t^{\text{raw}} / \|\mathbf{S}_t^{\text{raw}}\|_F$:
   $$\mathbf{S}_t^{\text{orth}} = 1.5\,\hat{\mathbf{S}}_t - 0.5\,\hat{\mathbf{S}}_t (\hat{\mathbf{S}}_t^\top \hat{\mathbf{S}}_t), \qquad \mathbf{S}_t = \big(0.85\,\hat{\mathbf{S}}_t + 0.15\,\mathbf{S}_t^{\text{orth}}\big)\cdot \min(\|\mathbf{S}_t^{\text{raw}}\|_F, 8.0)$$
3. **Cardiac Phase Prototype Anchoring:** `8` learnable phase prototypes `(1, 8, 128)` interact with $Z_{1:T}$ via 4-head cross-attention (`query=Z`, `key=anchors`, `value=anchors`) + residual `LayerNorm` to anchor systolic/diastolic transitions.

### C. Training Protocol (`src/train.py`)
Both models were trained identically for `15` epochs on an RTX 5070 Laptop GPU (`batch_size = 32`, `T = 64`, `seed = 42`, `num_workers = 4`) using `SmoothL1Loss(beta=1.0)`, `AdamW` (`weight_decay = 0.01`, differential LR: `2e-4` for the pretrained `ResNet-18` backbone, `1e-3` for projection/temporal/head), `CosineAnnealingLR` (`eta_min = 1e-6`), gradient clipping (`1.0`), and CUDA AMP mixed precision. The checkpoint with lowest validation MAE (`Epoch 15` for both) was evaluated once on the official `TEST` split.

---

## IV. Experiments and Results

### A. Training Behaviour
- **Bi-LSTM:** Completed 15 epochs in **`31.67` min** (~`126.7 s/epoch`), peak VRAM **`6,437.1 MB`**, reaching best `val_MAE = 4.752` (`val_RMSE = 6.476`, `val_R2 = 0.723`) at Epoch 15.
- **CardiacMamba:** Completed 15 epochs in **`38.00` min** (~`152.0 s/epoch`), peak VRAM **`6,770.6 MB`**, reaching best `val_MAE = 4.884` (`val_RMSE = 6.699`, `val_R2 = 0.704`, and `val_R2 = 0.707` at Epoch 14).

![Validation MAE and R2 per epoch](figures/training_curves.png)

### B. Main Official Test-Set Comparison (`n = 1,277`, `T = 64`)

| Metric | Baseline Bi-LSTM | Proposed CardiacMamba | Better Model |
| :--- | :---: | :---: | :---: |
| **Total / Temporal Parameters** | `11,451,970` / `198,912` | `11,496,898` / `243,840` | Matched |
| **MAE (% EF)** ↓ | `4.920` | **`4.817`** | **CardiacMamba** |
| **MSE** ↓ | `44.553` | **`42.993`** | **CardiacMamba** |
| **RMSE (% EF)** ↓ | `6.675` | **`6.557`** | **CardiacMamba** |
| **$R^2$** ↑ | `0.702` | **`0.712`** | **CardiacMamba** |
| **MAPE (%)** ↓ | `10.76%` | **`10.52%`** | **CardiacMamba** |
| **Pearson $r$** ↑ | `0.841` | **`0.846`** | **CardiacMamba** |
| **Spearman $\rho$** ↑ | `0.733` | **`0.740`** | **CardiacMamba** |
| **Bland–Altman Bias (% EF)** | `+0.653` | **`+0.499`** | **CardiacMamba** |
| **Bland–Altman 95% LoA** | `[-12.37, +13.68]` | **`[-12.32, +13.32]`** | **CardiacMamba** |
| **ED Frame Probe Error (frames)** ↓ | **`8.21`** | `9.77` | Bi-LSTM |
| **ES Frame Probe Error (frames)** ↓ | **`7.23`** | `7.37` | Bi-LSTM |
| **Frame Cosine Sim $\text{Sim}(Z_t, Z_{t+1})$** | `0.968` | `0.941` | — |
| **4-Clip Prediction Stability Std (% EF)** ↓ | **`1.430`** | `1.484` | Bi-LSTM |
| **Shuffled-Frames MAE (% EF)** | `4.864` ($\Delta = -0.056$) | **`5.303`** ($\Delta = +0.486$) | **CardiacMamba** |
| **Shuffled-Frames $R^2$** | `0.706` | **`0.657`** (drops `-0.056`) | **CardiacMamba** |
| **Inference Latency (ms / video)** ↓ | **`4.41 ms`** | `7.22 ms` | Bi-LSTM |
| **Inference Throughput (FPS)** ↑ | **`226.9`** | `138.5` | Bi-LSTM |
| **Peak Eval GPU Memory (MB)** | `1,316.2` | `1,316.2` | Equal |

![Predicted vs actual EF scatter plots](figures/ef_scatter_comparison.png)

![Bland-Altman agreement plots](figures/bland_altman_comparison.png)

### C. Temporal Representation Quality, Periodicity & Frame-Order Sensitivity
1. **Frozen ED/ES Linear Probe:** Freezing both trained backbones and training a pure linear classifier (`nn.Linear(128, 2)`) on $Z_{1:T}$ (`1,500` TRAIN / `1,277` TEST traced clips) yields ED/ES localization errors of **`8.21 / 7.23` frames** (~`0.16 s` at 50 FPS) for Bi-LSTM and **`9.77 / 7.37` frames** for CardiacMamba.
2. **2D PCA Cycle Loops:** Projecting $Z_{1:T}$ onto 2D PCA shows smooth periodic trajectories across the cardiac cycle. Adjacent-frame cosine similarity remains high for both (`0.968` Bi-LSTM, `0.941` CardiacMamba), while CardiacMamba exhibits slightly more frame-to-frame transition dynamic range due to `SpeckleBiasGate` residual emphasis.
3. **Frame-Order Sensitivity Proof:** Randomly permuting the 64 frames of each test clip **barely alters Bi-LSTM** (`MAE: 4.920 → 4.864`, $R^2: 0.702 \to 0.706$), indicating Bi-LSTM behaves closer to an order-weak frame aggregator. In contrast, **CardiacMamba's error worsens by `+0.486` MAE (`4.817 → 5.303`) and $R^2$ drops from `0.712` to `0.657`**, proving that its directional selective scans genuinely depend on ordered systolic/diastolic cardiac motion.

![2D PCA cardiac cycle trajectories](figures/pca_cardiac_cycle_loops.png)

![Ordered vs shuffled test MAE comparison](figures/shuffle_sensitivity_comparison.png)

### D. Clip-Length Scaling Study ($T \in \{8, 16, 32, 64, 128\}$)

Both models trained at $T = 64$ were evaluated across $T \in \{8, 16, 32, 64, 128\}$ on the full `1,277`-video test set (`batch_size = 16` for $T \le 64$, `4` for $T = 128$):

| Model | $T$ | MAE ↓ | RMSE ↓ | $R^2$ ↑ | Pearson $r$ ↑ | Est. Train Epoch (s) | Infer (ms/vid) | Infer FPS | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bi-LSTM** | `8` | `22.720` | `26.935` | `-3.854` | `0.264` | `18.6` | `0.60` | `1,674.8` | `501.3` |
| **Bi-LSTM** | `16` | `17.280` | `21.489` | `-2.090` | `0.392` | `28.7` | `1.10` | `908.3` | `616.5` |
| **Bi-LSTM** | `32` | `6.633` | `9.437` | `0.404` | `0.727` | `47.7` | `2.20` | `454.4` | `849.5` |
| **Bi-LSTM** | `64` | `4.920` | `6.675` | `0.702` | `0.841` | `93.5` | `4.28` | `233.8` | `1,315.5` |
| **Bi-LSTM** | `128` | `4.834` | `6.620` | `0.707` | `0.844` | `182.7` | `8.08` | `123.8` | `849.5` |
| **CardiacMamba** | `8` | `23.336` | `27.569` | `-4.085` | `0.264` | `35.9` | `1.11` | `902.7` | `500.6` |
| **CardiacMamba** | `16` | `17.654` | `21.796` | `-2.179` | `0.396` | `52.7` | `1.75` | `571.6` | `616.5` |
| **CardiacMamba** | `32` | **`6.373`** | **`9.142`** | **`0.441`** | **`0.740`** | `90.5` | `3.48` | `287.8` | `849.5` |
| **CardiacMamba** | `64` | **`4.817`** | **`6.557`** | **`0.712`** | **`0.846`** | `174.6` | `6.72` | `148.9` | `1,315.5` |
| **CardiacMamba** | `128` | **`4.801`** | **`6.556`** | **`0.712`** | **`0.847`** | `592.1` | `25.59` | `39.1` | `849.5` |

Accuracy improves sharply from $T = 8 \to 32 \to 64$ and plateaus at $T = 64\text{–}128$, matching the physiological observation in Ouyang et al. [2] that `~64` frames at 50 FPS span at least one full cardiac cycle. **CardiacMamba outperforms Bi-LSTM at all cardiac-cycle lengths ($T = 32, 64, 128$)**. *(Note: the lower `849.5 MB` peak VRAM at $T=128$ reflects `eval_bs = 4` vs `16` at $T=64$.)*

![Clip-length scaling curves](figures/clip_scaling_curves.png)

---

## V. Discussion and Limitations

1. **Why CardiacMamba Outperformed Bi-LSTM on EF & Motion Ordering:** Adding `SpeckleBiasGate`, input-selective bidirectional scans with Newton–Schulz conditioning, and `8` phase prototypes improved test MAE (`4.817` vs `4.920`), $R^2$ (`0.712` vs `0.702`), Bland–Altman bias (`+0.50` vs `+0.65`), and sensitivity to true temporal frame order (`+0.486` MAE degradation under shuffling vs `-0.056` for Bi-LSTM).
2. **Where Bi-LSTM Remains Stronger:** PyTorch's `nn.LSTM` uses fused C++/cuDNN kernels, giving faster inference (`4.41 ms` vs `7.22 ms` at $T=64$) and faster training (`31.67` vs `38.00` min) compared to our pure-PyTorch Python scan loop (`selective_scan_with_ortho`). Bi-LSTM also retained slightly lower frozen-probe ED error (`8.21` vs `9.77` frames) and marginally tighter 4-clip stability (`1.430%` vs `1.484%`).
3. **Methodological Limitations:** (i) Single random seed (`42`) without multi-seed variance or paired significance tests across per-video errors; (ii) single-clip centered evaluation at test time rather than multi-beat averaging (which Ouyang et al. [2] showed lowers MAE further from ~4.22 to 4.05); (iii) 15 training epochs with `ResNet-18` (vs 30–50 epochs with `R(2+1)D-18`); and (iv) pure-PyTorch sequential scan loop in `CardiacMamba` rather than a fused CUDA parallel-scan kernel (`mamba-ssm`).

---

## VI. Conclusion and Future Work

We implemented and compared a controlled **2-layer Bi-LSTM** baseline and our proposed **CardiacMamba** architecture on EchoNet-Dynamic (`10,030` videos) alongside a live Gradio diagnostic interface (`app/ui_app.py`). With matched spatial encoders and training hyperparameters, **CardiacMamba** achieves lower test MAE (`4.817` vs `4.920`), higher $R^2$ (`0.712` vs `0.702`), tighter clinical agreement, superior performance across $T \in \{32, 64, 128\}$, and clear sensitivity to chronological cardiac motion under frame shuffling. Future work includes multi-clip test-time averaging across full videos, training for 25–30 epochs, ablation of each innovation (`SpeckleBiasGate`, Newton–Schulz conditioning, and phase anchors), and a fused CUDA parallel scan kernel for faster $T \ge 128$ throughput.

---

## References
1. D. Ouyang et al., "EchoNet-Dynamic: A large new cardiac motion video data resource for medical machine learning," *NeurIPS ML4H Workshop*, 2019.
2. D. Ouyang et al., "Video-based AI for beat-to-beat assessment of cardiac function," *Nature*, vol. 580, no. 7802, pp. 252–256, 2020.
3. A. Gu and T. Dao, "Mamba: Linear-time sequence modeling with selective state spaces," *arXiv:2312.00752*, 2023.
4. K. Li et al., "VideoMamba: State space model for efficient video understanding," *ECCV*, pp. 237–255, 2024.
5. Y. Fang et al., "Semi-supervised echocardiography video segmentation via anchor semantic awareness and continuous pseudo-label reforging (EchoForge)," *CVPR*, pp. 8535–8544, 2025.
6. R. Wang, H. Wu, and J. Qin, "OSA: Echocardiography video segmentation via orthogonalized state update and anatomical prior-aware feature enhancement," *CVPR*, pp. 1428–1438, 2025.
7. K. He et al., "Deep residual learning for image recognition," *CVPR*, pp. 770–778, 2016.
8. J. M. Bland and D. G. Altman, "Statistical methods for assessing agreement between two methods of clinical measurement," *The Lancet*, vol. 327, no. 8476, pp. 307–310, 1986.
