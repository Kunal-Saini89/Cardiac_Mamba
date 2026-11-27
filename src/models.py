"""Shared 2D encoder, Bi-LSTM baseline, and Proposed CardiacMamba model.

Pipeline (Section 1.2 of Project 3):
    X_{1:T} -> FrameEncoder -> F_{1:T} -> TemporalModule -> Z_{1:T} -> AttentionPool -> Z_cardiac -> EF
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class FrameEncoder(nn.Module):
    """Shared 2D ResNet-18 applied independently to each frame (zero cross-frame mixing)."""

    def __init__(self, feature_dim=128, dropout=0.1, pretrained=True):
        super().__init__()
        try:
            weights = ResNet18_Weights.DEFAULT if pretrained else None
            backbone = resnet18(weights=weights)
        except Exception:
            backbone = resnet18(weights=None)

        # Average RGB stem weights into 1 channel so grayscale ultrasound works natively.
        old_conv = backbone.conv1
        new_conv = nn.Conv2d(1, old_conv.out_channels, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        backbone.conv1 = new_conv
        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.proj = nn.Sequential(
            nn.Linear(512, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, video):
        b, t, c, h, w = video.shape
        frames = video.reshape(b * t, c, h, w)

        # Chunk long eval batches (e.g. T=128) so GPU memory stays comfortable.
        if not self.training and frames.shape[0] > 1024:
            parts = [self.backbone(frames[i : i + 1024]) for i in range(0, frames.shape[0], 1024)]
            spatial = torch.cat(parts, dim=0)
        else:
            spatial = self.backbone(frames)

        features = self.proj(spatial)
        return features.reshape(b, t, -1)


class BiLSTMTemporal(nn.Module):
    """Baseline temporal model: 2-layer Bidirectional LSTM with residual norm."""

    def __init__(self, feature_dim=128, hidden_size=64, num_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.norm(x + out)


class SpeckleBiasGate(nn.Module):
    """Innovation 1: Separate slow ultrasound brightness/speckle drift from wall motion."""

    def __init__(self, dim=128, kernel_size=9):
        super().__init__()
        self.kernel_size = kernel_size
        self.gate = nn.Linear(dim * 2, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        # Local temporal average gives slow background bias; residual keeps sharp motion.
        x_t = x.transpose(1, 2)
        pad = self.kernel_size // 2
        if x_t.shape[-1] > 1:
            x_pad = F.pad(x_t, (pad, pad), mode="replicate")
            low_freq = F.avg_pool1d(x_pad, kernel_size=self.kernel_size, stride=1).transpose(1, 2)
        else:
            low_freq = x

        motion = x - low_freq
        g = torch.sigmoid(self.gate(torch.cat([x, motion], dim=-1)))
        return self.norm(x + g * motion)


def selective_scan_with_ortho(u, delta, a_log, b_mat, c_mat, d_skip):
    """Pure-PyTorch selective SSM scan + Innovation 2 (Newton-Schulz state conditioning).

    Keeping the hidden state matrix well-conditioned stops singular-value rank collapse
    on long ultrasound clips (T=64, 128) while keeping healthy vs weak motion amplitudes.
    """
    b, t, d_in = u.shape
    d_state = a_log.shape[1]

    a = -torch.exp(a_log.float())  # Negative decay guarantees stability
    dt = delta.float()

    # Precompute discrete A_bar and B_bar * u across all T steps on GPU
    d_a = torch.exp(dt.unsqueeze(-1) * a.unsqueeze(0).unsqueeze(0))
    d_bu = (dt * u.float()).unsqueeze(-1) * b_mat.float().unsqueeze(2)

    a_steps = d_a.unbind(dim=1)
    bu_steps = d_bu.unbind(dim=1)
    c_steps = c_mat.float().unbind(dim=1)

    state = u.new_zeros((b, d_in, d_state), dtype=torch.float32)
    outs = []

    for step in range(t):
        state = a_steps[step] * state + bu_steps[step]

        # Lightweight 1-step Newton-Schulz orthogonal conditioning (prevents rank collapse)
        s_norm = torch.linalg.matrix_norm(state, keepdim=True).clamp(min=1e-6)
        s_unit = state / s_norm
        gram = torch.bmm(s_unit.transpose(1, 2), s_unit)
        s_ortho = 1.5 * s_unit - 0.5 * torch.bmm(s_unit, gram)
        state = (0.85 * s_unit + 0.15 * s_ortho) * s_norm.clamp(max=8.0)

        y_step = torch.sum(state * c_steps[step].unsqueeze(1), dim=-1)
        outs.append(y_step)

    y = torch.stack(outs, dim=1).to(u.dtype)
    return y + u * d_skip.unsqueeze(0).unsqueeze(0)


class _SelectiveSSMBranch(nn.Module):
    """One directional selective SSM branch (forward = systole, backward = diastole)."""

    def __init__(self, d_inner, d_state=16, d_conv=4):
        super().__init__()
        self.dt_rank = max(8, d_inner // 16)
        self.conv1d = nn.Conv1d(d_inner, d_inner, kernel_size=d_conv, groups=d_inner, padding=d_conv - 1)
        self.proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner, bias=True)

        a_init = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        self.a_log = nn.Parameter(torch.log(a_init))
        self.d_skip = nn.Parameter(torch.ones(d_inner))

    def forward(self, x_branch):
        t = x_branch.shape[1]
        u = self.conv1d(x_branch.transpose(1, 2))[:, :, :t].transpose(1, 2)
        u = F.silu(u)

        dt_raw, b_t, c_t = torch.split(
            self.proj(u), [self.dt_rank, self.a_log.shape[1], self.a_log.shape[1]], dim=-1
        )
        delta = F.softplus(self.dt_proj(dt_raw))
        return selective_scan_with_ortho(u, delta, self.a_log, b_t, c_t, self.d_skip)


class CardiacMambaTemporal(nn.Module):
    """Proposed Temporal Mamba with 3 cardiac-motion innovations:
    1. SpeckleBiasGate: filters slow ultrasound drift before scanning.
    2. Bidirectional Selective SSM + Orthogonalized State Conditioning: tracks systole & diastole without rank collapse.
    3. Periodic Phase Anchors: cross-attention to learnable heartbeat phase prototypes.
    """

    def __init__(self, feature_dim=128, d_state=16, d_conv=4, expand=2, num_phase_anchors=8, dropout=0.1):
        super().__init__()
        d_inner = int(feature_dim * expand)

        # 1. Speckle & acoustic-bias filtering
        self.speckle_gate = SpeckleBiasGate(feature_dim, kernel_size=9)

        # 2. Bidirectional selective state-space scan
        self.norm_in = nn.LayerNorm(feature_dim)
        self.in_proj = nn.Linear(feature_dim, d_inner * 2, bias=False)
        self.fwd_ssm = _SelectiveSSMBranch(d_inner, d_state=d_state, d_conv=d_conv)
        self.bwd_ssm = _SelectiveSSMBranch(d_inner, d_state=d_state, d_conv=d_conv)
        self.out_proj = nn.Linear(d_inner, feature_dim, bias=False)
        self.drop = nn.Dropout(dropout)
        self.norm_ssm = nn.LayerNorm(feature_dim)

        # 3. Periodic cardiac phase prototypes (ED filling <-> ES contraction)
        self.phase_anchors = nn.Parameter(torch.randn(1, num_phase_anchors, feature_dim) * 0.02)
        self.phase_attn = nn.MultiheadAttention(feature_dim, num_heads=4, dropout=dropout, batch_first=True)
        self.norm_phase = nn.LayerNorm(feature_dim)

    def forward(self, x):
        x = self.speckle_gate(x)

        h = self.norm_in(x)
        x_branch, z_gate = self.in_proj(h).chunk(2, dim=-1)
        y_fwd = self.fwd_ssm(x_branch)
        y_bwd = torch.flip(self.bwd_ssm(torch.flip(x_branch, dims=[1])), dims=[1])

        z = self.norm_ssm(x + self.drop(self.out_proj((y_fwd + y_bwd) * F.silu(z_gate))))

        anchors = self.phase_anchors.expand(z.shape[0], -1, -1)
        phase_ctx, _ = self.phase_attn(query=z, key=anchors, value=anchors)
        return self.norm_phase(z + phase_ctx)


class TemporalAttentionPooling(nn.Module):
    """Shared attention pooling: Z_{1:T} -> Z_cardiac."""

    def __init__(self, feature_dim=128):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.Tanh(),
            nn.Linear(feature_dim // 2, 1),
        )

    def forward(self, z):
        weights = torch.softmax(self.scorer(z).squeeze(-1), dim=1)
        pooled = torch.sum(z * weights.unsqueeze(-1), dim=1)
        return pooled, weights


class EFHead(nn.Module):
    """Shared regression head outputting predicted Ejection Fraction (EF%)."""

    def __init__(self, feature_dim=128, dropout=0.1, init_mean=55.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        # Start near clinical mean EF (~55%) so training immediately learns motion.
        nn.init.constant_(self.net[-1].bias, float(init_mean))

    def forward(self, z_cardiac):
        return self.net(z_cardiac).squeeze(-1)


class CardiacEFModel(nn.Module):
    """Complete model differing ONLY in the temporal block ('bilstm' vs 'mamba')."""

    def __init__(self, model_type="mamba", cfg=None, pretrained_encoder=True):
        super().__init__()
        mcfg = cfg["model"]
        dim = int(mcfg["feature_dim"])
        drop = float(mcfg["dropout"])

        self.model_type = model_type.lower().strip()
        self.encoder = FrameEncoder(feature_dim=dim, dropout=drop, pretrained=pretrained_encoder)

        if self.model_type == "bilstm":
            self.temporal = BiLSTMTemporal(
                feature_dim=dim,
                hidden_size=int(mcfg["lstm_hidden"]),
                num_layers=int(mcfg["lstm_layers"]),
                dropout=drop,
            )
        elif self.model_type == "mamba":
            self.temporal = CardiacMambaTemporal(
                feature_dim=dim,
                d_state=int(mcfg["mamba_d_state"]),
                d_conv=int(mcfg["mamba_d_conv"]),
                expand=int(mcfg["mamba_expand"]),
                num_phase_anchors=int(mcfg["num_phase_anchors"]),
                dropout=drop,
            )
        else:
            raise ValueError(f"Unknown model_type: {model_type}. Use 'bilstm' or 'mamba'.")

        self.pooling = TemporalAttentionPooling(feature_dim=dim)
        self.head = EFHead(feature_dim=dim, dropout=drop)

    def forward(self, video, return_features=False):
        f_seq = self.encoder(video)         # F_{1:T}
        z_seq = self.temporal(f_seq)        # Z_{1:T}
        z_cardiac, weights = self.pooling(z_seq)
        ef_pred = self.head(z_cardiac)

        if return_features:
            return ef_pred, z_seq, weights
        return ef_pred

    def count_params(self):
        total = sum(p.numel() for p in self.parameters())
        temporal = sum(p.numel() for p in self.temporal.parameters())
        return total, temporal
