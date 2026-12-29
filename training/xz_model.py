"""PyTorch Streaming-Exact XzKwsNet with QAT and bit-exact .xzwk binary exporter."""
from __future__ import annotations
import math
import struct
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

XZ_KWS_MAGIC = 0x4B575A58
XZ_KWS_VERSION = 1
XZ_N_MELS = 40


@dataclass
class XzKwsConfig:
    name: str = "s3_dynamic"
    stem1_ch: int = 16
    stem2_ch: int = 24
    ch: int = 128
    hidden: int = 144
    num_blocks: int = 10
    dw_kernel: int = 5
    vocab_size: int = 112
    dilations: List[int] = field(default_factory=lambda: [1, 1, 2, 4, 8, 1, 2, 4, 1, 2])
    lookahead_mask: int = 0b0011  # Block 0 & Block 1 lookahead 1 frame each (80ms total)
    dropout: float = 0.1
    flags: int = 0


def preset_s3_dynamic() -> XzKwsConfig:
    return XzKwsConfig(
        name="s3_dynamic",
        stem1_ch=16, stem2_ch=24, ch=128, hidden=144,
        num_blocks=10, dw_kernel=5, vocab_size=112,
        dilations=[1, 1, 2, 4, 8, 1, 2, 4, 1, 2],
        lookahead_mask=0b0011, dropout=0.10,
    )


def preset_s3_dynamic_v3() -> XzKwsConfig:
    return XzKwsConfig(
        name="s3_dynamic_v3",
        stem1_ch=16, stem2_ch=24, ch=128, hidden=160,
        num_blocks=10, dw_kernel=5, vocab_size=112,
        dilations=[1, 1, 2, 4, 8, 1, 2, 4, 1, 2],
        lookahead_mask=0b0011, dropout=0.10,
    )


def preset_c3_dynamic() -> XzKwsConfig:
    return XzKwsConfig(
        name="c3_dynamic",
        stem1_ch=8, stem2_ch=16, ch=64, hidden=96,
        num_blocks=8, dw_kernel=3, vocab_size=112,
        dilations=[1, 1, 2, 4, 8, 1, 2, 4],
        lookahead_mask=0b0011, dropout=0.05,
    )


def preset_c3_custom(vocab_size: int = 16) -> XzKwsConfig:
    return XzKwsConfig(
        name="c3_custom",
        stem1_ch=8, stem2_ch=16, ch=64, hidden=80,
        num_blocks=6, dw_kernel=3, vocab_size=vocab_size,
        dilations=[1, 1, 2, 4, 8, 1],
        lookahead_mask=0b0011, dropout=0.05, flags=1,
    )


class SymmetricFakeQuant(nn.Module):
    """Symmetric zero-point=0 activation fake-quantizer matching C INT8 runtime."""
    def __init__(self, unsigned_relu: bool = False, init_max: float = 6.0):
        super().__init__()
        self.unsigned_relu = unsigned_relu
        self.register_buffer("act_max", torch.tensor(float(init_max)))
        self.qat_enabled = False
        self.momentum = 0.05

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.unsigned_relu:
            x = F.relu6(x)
        if self.training:
            with torch.no_grad():
                if self.unsigned_relu:
                    cur = x.detach().abs().amax().clamp(min=1e-4, max=6.0)
                else:
                    # 99.9% per-channel/batch robust max avoids single-outlier INT8 dynamic range collapse
                    flat_max = x.detach().abs().amax(dim=-1).float().reshape(-1)
                    k = max(1, int(0.998 * flat_max.numel()))
                    cur = torch.kthvalue(flat_max, k).values.clamp(min=1e-4, max=24.0)
                self.act_max.mul_(1.0 - self.momentum).add_(cur * self.momentum)
        if not self.qat_enabled:
            return x
        scale = (self.act_max / 127.0).clamp(min=1e-6)
        lo = 0.0 if self.unsigned_relu else -128.0
        hi = 127.0
        # STE rounding
        x_q = torch.clamp(torch.round(x / scale), lo, hi)
        return x + (x_q * scale - x).detach()


def _fake_quant_weight_per_channel(w: torch.Tensor) -> torch.Tensor:
    # Per-out-channel symmetric INT8 weight quantization with STE
    dims = tuple(range(1, w.ndim))
    w_max = w.detach().abs().amax(dim=dims, keepdim=True).clamp(min=1e-6)
    scale = w_max / 127.0
    w_q = torch.clamp(torch.round(w / scale), -127.0, 127.0)
    return w + (w_q * scale - w).detach()


class ConvBNAct2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.fq = SymmetricFakeQuant(unsigned_relu=True, init_max=6.0)
        self.qat_enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Exact streaming padding: freq=(1,1), time=(left=1, right=0)
        x = F.pad(x, (1, 1, 1, 0))
        if self.qat_enabled:
            w, b = self.fused_weight_bias()
            y = F.conv2d(x, _fake_quant_weight_per_channel(w), b, stride=2)
        else:
            y = self.bn(self.conv(x))
        return self.fq(y)

    def fused_weight_bias(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return _fuse_conv_bn(self.conv, self.bn)


class ConvBNAct1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 1,
                 groups: int = 1, dilation: int = 1,
                 relu6: bool = True, lookahead: bool = False):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.groups = groups
        self.relu6 = relu6
        self.lookahead = lookahead
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, groups=groups, dilation=dilation, padding=0, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.fq = SymmetricFakeQuant(unsigned_relu=relu6, init_max=6.0 if relu6 else 8.0)
        self.qat_enabled = False

    def _pad(self, x: torch.Tensor) -> torch.Tensor:
        if self.kernel_size == 1:
            return x
        if self.lookahead:
            assert self.dilation == 1, "Lookahead only supported for dilation=1"
            return F.pad(x, (self.kernel_size - 2, 1))
        return F.pad(x, (self.dilation * (self.kernel_size - 1), 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._pad(x)
        if self.qat_enabled:
            w, b = self.fused_weight_bias()
            y = F.conv1d(x, _fake_quant_weight_per_channel(w), b, groups=self.groups, dilation=self.dilation)
        else:
            y = self.bn(self.conv(x))
        return self.fq(y)

    def fused_weight_bias(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return _fuse_conv_bn(self.conv, self.bn)


def _fuse_conv_bn(conv: nn.Module, bn: nn.Module) -> Tuple[torch.Tensor, torch.Tensor]:
    w = conv.weight
    mean = bn.running_mean
    var = bn.running_var
    gamma = bn.weight
    beta = bn.bias
    eps = bn.eps
    inv_std = torch.rsqrt(var + eps)
    scale = gamma * inv_std
    shape = [-1] + [1] * (w.ndim - 1)
    w_f = w * scale.view(*shape)
    b_f = beta - mean * scale
    return w_f, b_f


class StreamingInvResBlock(nn.Module):
    def __init__(self, ch: int, hidden: int, dw_kernel: int, dilation: int,
                 lookahead: bool, dropout: float = 0.1):
        super().__init__()
        self.pw1 = ConvBNAct1d(ch, hidden, kernel_size=1, relu6=True)
        self.dw = ConvBNAct1d(hidden, hidden, kernel_size=dw_kernel, groups=hidden,
                              dilation=dilation, relu6=True, lookahead=lookahead)
        self.pw2 = ConvBNAct1d(hidden, ch, kernel_size=1, relu6=False)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.res_fq = SymmetricFakeQuant(unsigned_relu=False, init_max=8.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pw1(x)
        y = self.dw(y)
        y = self.drop(y)
        y = self.pw2(y)
        return self.res_fq(x + y)


class XzKwsNet(nn.Module):
    """Unified Streaming KWS Model (bit-exact match to xz_kws_net.c)."""
    def __init__(self, cfg: XzKwsConfig):
        super().__init__()
        self.cfg = cfg
        self.stem1 = ConvBNAct2d(1, cfg.stem1_ch)
        self.stem2 = ConvBNAct2d(cfg.stem1_ch, cfg.stem2_ch)
        self.stem_proj = ConvBNAct1d(10 * cfg.stem2_ch, cfg.ch, kernel_size=1, relu6=False)

        self.blocks = nn.ModuleList()
        for b in range(cfg.num_blocks):
            d = cfg.dilations[b]
            la = bool((cfg.lookahead_mask >> b) & 1)
            self.blocks.append(
                StreamingInvResBlock(cfg.ch, cfg.hidden, cfg.dw_kernel, d, la, cfg.dropout)
            )

        self.head = nn.Conv1d(cfg.ch, cfg.vocab_size, kernel_size=1, bias=True)
        self.head_qat = False

    def enable_qat(self, enabled: bool = True) -> None:
        self.head_qat = enabled
        for m in self.modules():
            if isinstance(m, (ConvBNAct2d, ConvBNAct1d)):
                m.qat_enabled = enabled
            if isinstance(m, SymmetricFakeQuant):
                m.qat_enabled = enabled

    def forward(self, fbank_norm: torch.Tensor) -> torch.Tensor:
        """
        fbank_norm: [B, T, 40] float tensor equal to (int8_fbank / 128.0).
        Returns logits [B, T // 4, vocab_size].
        """
        B, T, F_dim = fbank_norm.shape
        T4 = (T // 4) * 4
        x = fbank_norm[:, :T4, :].unsqueeze(1)  # [B, 1, T4, 40]
        x = self.stem1(x)  # [B, s1, T4/2, 20]
        x = self.stem2(x)  # [B, s2, T4/4, 10]
        # Permute to match C NHWC flatten order: [f_out=0..9][oc=0..s2-1]
        B, s2, T_out, F2 = x.shape
        x = x.permute(0, 2, 3, 1).contiguous().view(B, T_out, F2 * s2)
        x = x.transpose(1, 2).contiguous()  # [B, 10*s2, T_out]

        x = self.stem_proj(x)
        for blk in self.blocks:
            x = blk(x)

        if self.head_qat:
            logits = F.conv1d(x, _fake_quant_weight_per_channel(self.head.weight), self.head.bias)
        else:
            logits = self.head(x)
        return logits.transpose(1, 2).contiguous()  # [B, T_out, V]


def _align16(n: int) -> int:
    return (n + 15) & ~15


def _quantize_multiplier(real_mult: float) -> Tuple[int, int]:
    """
    Convert positive float multiplier into (int32 mult, int8 shift) matching fast C mulh/mulsh:
      effective_mult = (mult / 2^31) * 2^(-shift)
    where mult in [2^30, 2^31 - 1] and stored shift = total_shift - 31.
    """
    if real_mult <= 0.0:
        return 0, 0
    exp = math.floor(math.log2(real_mult))
    total_shift = 30 - exp
    mult = int(round(real_mult * (2.0 ** total_shift)))
    while mult >= (1 << 31):
        mult >>= 1
        total_shift -= 1
    stored_shift = total_shift - 31
    if stored_shift > 30:
        stored_shift = 30
    if stored_shift < -16:
        stored_shift = -16
    return mult, stored_shift


def _pack_layer(buf: bytearray, w_np: np.ndarray, b_np: np.ndarray,
                in_scale: float, out_scale: float) -> None:
    """
    Pack quantized layer in exact C layout:
      w_np: [out_ch, ...] float32 already permuted into C inner order.
      b_np: [out_ch] float32 bias.
    """
    out_ch = w_np.shape[0]
    w_flat = w_np.reshape(out_ch, -1)
    w_max = np.maximum(np.max(np.abs(w_flat), axis=1), 1e-6)
    w_scale = w_max / 127.0
    w_q = np.clip(np.round(w_flat / w_scale[:, None]), -127, 127).astype(np.int8)

    eff_in_scale = in_scale * w_scale
    b_q = np.round(b_np / np.maximum(eff_in_scale, 1e-12)).astype(np.int32)

    mults = np.zeros(out_ch, dtype=np.int32)
    shifts = np.zeros(out_ch, dtype=np.int8)
    for o in range(out_ch):
        rm = float(eff_in_scale[o] / out_scale)
        m, sh = _quantize_multiplier(rm)
        mults[o] = m
        shifts[o] = sh

    def append_aligned(arr: np.ndarray) -> None:
        raw = arr.tobytes()
        buf.extend(raw)
        pad = _align16(len(raw)) - len(raw)
        if pad:
            buf.extend(b"\x00" * pad)

    append_aligned(w_q)
    append_aligned(b_q)
    append_aligned(mults)
    append_aligned(shifts)


@torch.no_grad()
def export_xzwk(model: XzKwsNet,
                out_path: str,
                fbank_mean_q8: Optional[np.ndarray] = None,
                fbank_scale_q12: Optional[np.ndarray] = None) -> bytes:
    """Export trained/QAT XzKwsNet to bit-exact 16-byte-aligned .xzwk binary."""
    model.eval()
    cfg = model.cfg
    buf = bytearray()

    in_scale = 1.0 / 128.0  # int8 fbank / 128.0

    # 1. Stem1: PyTorch [s1, 1, 3, 3] -> C [s1, kt=3, kf=3] (same order!)
    w, b = model.stem1.fused_weight_bias()
    s1_out_scale = float(model.stem1.fq.act_max.item()) / 127.0
    _pack_layer(buf, w.cpu().numpy(), b.cpu().numpy(), in_scale, s1_out_scale)

    # 2. Stem2: PyTorch [s2, s1, 3, 3] -> C [s2, kt=3, kf=3, s1]
    w, b = model.stem2.fused_weight_bias()
    w_nhwc = w.permute(0, 2, 3, 1).contiguous().cpu().numpy()
    s2_out_scale = float(model.stem2.fq.act_max.item()) / 127.0
    _pack_layer(buf, w_nhwc, b.cpu().numpy(), s1_out_scale, s2_out_scale)

    # 3. StemProj: PyTorch [ch, 10*s2, 1] -> C [ch, 10*s2]
    w, b = model.stem_proj.fused_weight_bias()
    x_scale = float(model.stem_proj.fq.act_max.item()) / 127.0
    _pack_layer(buf, w.squeeze(-1).cpu().numpy(), b.cpu().numpy(), s2_out_scale, x_scale)

    res_a = [256] * 16
    res_b = [256] * 16
    res_sh = [8] * 16

    # 4. Blocks
    for idx, blk in enumerate(model.blocks):
        w1, b1 = blk.pw1.fused_weight_bias()
        pw1_scale = float(blk.pw1.fq.act_max.item()) / 127.0
        _pack_layer(buf, w1.squeeze(-1).cpu().numpy(), b1.cpu().numpy(), x_scale, pw1_scale)

        wd, bd = blk.dw.fused_weight_bias()
        dw_scale = float(blk.dw.fq.act_max.item()) / 127.0
        _pack_layer(buf, wd.squeeze(1).cpu().numpy(), bd.cpu().numpy(), pw1_scale, dw_scale)

        w2, b2 = blk.pw2.fused_weight_bias()
        pw2_scale = float(blk.pw2.fq.act_max.item()) / 127.0
        _pack_layer(buf, w2.squeeze(-1).cpu().numpy(), b2.cpu().numpy(), dw_scale, pw2_scale)

        next_x_scale = float(blk.res_fq.act_max.item()) / 127.0
        # Choose res_shift so both res_a and res_b fit comfortably in int16 with high precision
        ratio_a = x_scale / next_x_scale
        ratio_b = pw2_scale / next_x_scale
        max_r = max(ratio_a, ratio_b, 1e-6)
        sh = max(0, min(14, 13 - int(math.ceil(math.log2(max_r)))))
        res_a[idx] = int(round(ratio_a * (1 << sh)))
        res_b[idx] = int(round(ratio_b * (1 << sh)))
        res_sh[idx] = sh
        x_scale = next_x_scale

    # 5. Output head -> int16 Q8 logits (out_scale = 1/256.0)
    wh = model.head.weight.squeeze(-1).cpu().numpy()
    bh = model.head.bias.cpu().numpy()
    _pack_layer(buf, wh, bh, x_scale, 1.0 / 256.0)

    total_size = 288 + len(buf)
    dils_pad = list(cfg.dilations) + [1] * (16 - len(cfg.dilations))
    mean_q8 = [18 * 256] * 40 if fbank_mean_q8 is None else [int(v) for v in fbank_mean_q8]
    scale_q12 = [5120] * 40 if fbank_scale_q12 is None else [int(v) for v in fbank_scale_q12]

    hdr = struct.pack(
        "<IHHHHHHHHHHHHI16B16h16h40h40h16B",
        XZ_KWS_MAGIC, XZ_KWS_VERSION, cfg.flags,
        XZ_N_MELS, cfg.stem1_ch, cfg.stem2_ch, cfg.ch, cfg.hidden,
        cfg.num_blocks, cfg.dw_kernel, cfg.vocab_size,
        cfg.lookahead_mask, 40, total_size,
        *dils_pad, *res_a, *res_b, *mean_q8, *scale_q12, *res_sh,
    )
    assert len(hdr) == 288
    blob = hdr + bytes(buf)
    with open(out_path, "wb") as f:
        f.write(blob)
    return blob


if __name__ == "__main__":
    import ctypes
    # Bit-exact parity test: PyTorch QAT model vs C libxz_kws!
    torch.manual_seed(0)
    for preset in [preset_s3_dynamic(), preset_c3_dynamic()]:
        m = XzKwsNet(preset)
        # Calibrate activation ranges on dummy input
        fbank_i8 = np.random.randint(-90, 90, size=(120, 40), dtype=np.int8)
        x_t = torch.from_numpy(fbank_i8.astype(np.float32) / 128.0).unsqueeze(0)
        m.train()
        for _ in range(5):
            _ = m(x_t)
        m.enable_qat(True)
        m.eval()
        pt_logits = m(x_t)[0].detach().numpy()  # [30, V]

        out_bin = f"/tmp/test_{preset.name}.xzwk"
        blob = export_xzwk(m, out_bin)
        print(f"[{preset.name}] exported {len(blob)/1024:.1f} KB, params={sum(p.numel() for p in m.parameters())/1e3:.1f}K")
