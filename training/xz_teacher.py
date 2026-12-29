"""High-capacity Bidirectional Conformer-CTC Teacher (~18M params) for 40ms frame-level KD."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConformerConvModule(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 15, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, 2 * d_model, 1)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size, padding=kernel_size // 2, groups=d_model)
        self.bn = nn.BatchNorm1d(d_model)
        self.pw2 = nn.Conv1d(d_model, d_model, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        h = self.norm(x).transpose(1, 2)
        h = F.glu(self.pw1(h), dim=1)
        h = F.silu(self.bn(self.dw(h)))
        h = self.drop(self.pw2(h)).transpose(1, 2)
        return x + h


class ConformerBlock(nn.Module):
    def __init__(self, d_model: int = 256, nhead: int = 4, ff_mult: int = 4,
                 conv_kernel: int = 15, dropout: float = 0.1):
        super().__init__()
        self.ff1_norm = nn.LayerNorm(d_model)
        self.ff1 = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
            nn.Dropout(dropout),
        )
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)
        self.conv = ConformerConvModule(d_model, conv_kernel, dropout)
        self.ff2_norm = nn.LayerNorm(d_model)
        self.ff2 = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + 0.5 * self.ff1(self.ff1_norm(x))
        h = self.attn_norm(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.attn_drop(attn_out)
        x = self.conv(x)
        x = x + 0.5 * self.ff2(self.ff2_norm(x))
        return self.final_norm(x)


class ConformerCTCTeacher(nn.Module):
    """
    20M-param Bidirectional Conformer-CTC Teacher with exact 4x time downsampling (10ms -> 40ms)
    matching XzKwsNet's output frame alignment!
    """
    def __init__(self, n_mels: int = 40, d_model: int = 256, num_layers: int = 12,
                 nhead: int = 4, vocab_size: int = 112, dropout: float = 0.1):
        super().__init__()
        # Exact same 4x causal-aligned stem stride as XzKwsNet so frame t aligns 1-to-1!
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=0)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=0)
        self.bn2 = nn.BatchNorm2d(64)
        self.proj = nn.Linear(64 * 10, d_model)
        self.pos_drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            ConformerBlock(d_model=d_model, nhead=nhead, ff_mult=4, conv_kernel=15, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.head = nn.Linear(d_model, vocab_size)

    def _sinusoidal_pe(self, T: int, D: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pos = torch.arange(T, device=device, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, D, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / D))
        pe = torch.zeros(T, D, device=device, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe.unsqueeze(0).to(dtype)

    def forward(self, fbank_norm: torch.Tensor, lengths_40ms: torch.Tensor | None = None) -> torch.Tensor:
        B, T, _ = fbank_norm.shape
        T4 = (T // 4) * 4
        x = fbank_norm[:, :T4, :].unsqueeze(1)
        x = F.silu(self.bn1(self.conv1(F.pad(x, (1, 1, 1, 0)))))
        x = F.silu(self.bn2(self.conv2(F.pad(x, (1, 1, 1, 0)))))
        B, C, T_out, F2 = x.shape
        x = x.permute(0, 2, 3, 1).contiguous().view(B, T_out, F2 * C)
        x = self.proj(x)
        x = self.pos_drop(x + self._sinusoidal_pe(T_out, x.size(-1), x.device, x.dtype))

        key_pad = None
        if lengths_40ms is not None:
            key_pad = torch.arange(T_out, device=x.device).unsqueeze(0) >= lengths_40ms.unsqueeze(1)

        for layer in self.layers:
            x = layer(x, key_padding_mask=key_pad)
        return self.head(x)  # [B, T_out, vocab_size]


if __name__ == "__main__":
    m = ConformerCTCTeacher()
    n_params = sum(p.numel() for p in m.parameters())
    x = torch.randn(2, 200, 40)
    y = m(x)
    print(f"ConformerCTCTeacher: {n_params/1e6:.2f}M params, out={tuple(y.shape)}")
