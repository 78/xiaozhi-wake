"""
GPU-Accelerated Multi-Head Trainer for xiaozhi-wake (Uni448):
  - Decouples the 448 logits into two independent CTC heads:
      * Head 0 (Mandarin): [0..405]  (0 = <zh_blank>, 1..405 = 405 whole Mandarin syllables)
      * Head 1 (English):  [445, 406..444] (445 = <en_blank>, 406..444 = 39 ARPAbet phonemes)
  - Supports three modes:
      * --mode teacher : 12-layer Conformer CTC teacher (for knowledge distillation)
      * --mode small   : ch=128, hidden=144, 10 blocks (~499 KB INT8, 19.7 KB SRAM arena)
      * --mode tiny    : ch=64,  hidden=96,   8 blocks (~160 KB INT8,  8.0 KB SRAM arena)
  - Includes:
      * Cross-lingual negative-blank supervision + blank-logit bias alignment
      * On-the-fly GPU code-switching splicing (ZH+EN and EN+ZH boundaries)
      * Sharp-tail distillation annealing (KD -> hard CTC before QAT)
      * Mild high-confidence non-blank entropy sharpening
      * AFE-style high-pass + mel-band spectral tilt + RIR + babble/colored noise + speed/pitch aug
      * Quantization-Aware Training (QAT) and direct 16-byte aligned .xzwk export
"""
from __future__ import annotations
import argparse
import copy
import glob
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from xz_uni448 import UNI448_EN_START, UNI448_VOCAB_SIZE, tokens_112_to_uni448  # noqa: E402
from xz_model import XzKwsConfig, XzKwsNet, export_xzwk  # noqa: E402
from xz_teacher import ConformerCTCTeacher  # noqa: E402
from xz_gpu_dsp import GpuAcousticAug, GpuXzFbank  # noqa: E402

UNI448_ZH_BLANK = 0
UNI448_EN_BLANK = 445


def preset_small_uni448() -> XzKwsConfig:
    return XzKwsConfig(
        name="xzwk_v1_small",
        stem1_ch=16, stem2_ch=24, ch=128, hidden=144,
        num_blocks=10, dw_kernel=5, vocab_size=UNI448_VOCAB_SIZE,
        dilations=[1, 1, 2, 4, 8, 1, 2, 4, 1, 2],
        lookahead_mask=0b0011, dropout=0.10,
    )


def preset_tiny_uni448() -> XzKwsConfig:
    return XzKwsConfig(
        name="xzwk_v1_tiny",
        stem1_ch=8, stem2_ch=16, ch=64, hidden=96,
        num_blocks=8, dw_kernel=3, vocab_size=UNI448_VOCAB_SIZE,
        dilations=[1, 1, 2, 4, 8, 1, 2, 4],
        lookahead_mask=0b0011, dropout=0.05,
    )


class BucketBatchSampler(Sampler[List[int]]):
    """Length-bucketed batch sampler to minimize padding waste."""

    def __init__(self, lengths: List[int], batch_size: int, shuffle: bool = True,
                 drop_last: bool = False, mega_mult: int = 32):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.mega_size = batch_size * mega_mult

    def __iter__(self) -> Iterator[List[int]]:
        n = len(self.lengths)
        indices = list(range(n))
        if self.shuffle:
            random.shuffle(indices)
            batches: List[List[int]] = []
            for start in range(0, n, self.mega_size):
                chunk = indices[start:start + self.mega_size]
                chunk.sort(key=lambda i: self.lengths[i])
                for b0 in range(0, len(chunk), self.batch_size):
                    b = chunk[b0:b0 + self.batch_size]
                    if len(b) == self.batch_size or not self.drop_last:
                        batches.append(b)
            random.shuffle(batches)
            for b in batches:
                yield b
        else:
            indices.sort(key=lambda i: self.lengths[i])
            for b0 in range(0, n, self.batch_size):
                b = indices[b0:b0 + self.batch_size]
                if len(b) == self.batch_size or not self.drop_last:
                    yield b

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.998):
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def spec_augment(x: torch.Tensor, freq_masks: int = 2, max_f: int = 5,
                 time_masks: int = 2, max_t: int = 18) -> torch.Tensor:
    B, T, F_dim = x.shape
    x = x.clone()
    for _ in range(freq_masks):
        f = random.randint(1, max_f)
        f0 = random.randint(0, max(0, F_dim - f))
        x[:, :, f0:f0 + f] = 0.0
    for _ in range(time_masks):
        t = random.randint(1, min(max_t, max(1, T // 6)))
        t0 = random.randint(0, max(0, T - t))
        x[:, t0:t0 + t, :] = 0.0
    return x


def slice_dual_heads(logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split [B, T, 448] into zh_logits [B, T, 406] and en_logits [B, T, 40] (index 0 = en_blank 445)."""
    zh = logits[..., :UNI448_EN_START]
    en = torch.cat([logits[..., UNI448_EN_BLANK:UNI448_EN_BLANK + 1],
                    logits[..., UNI448_EN_START:UNI448_EN_START + 39]], dim=-1)
    return zh, en


def masked_kl_loss(s_logits: torch.Tensor, t_logits: torch.Tensor,
                   lengths: torch.Tensor, temperature: float = 1.4) -> torch.Tensor:
    B, T, _ = s_logits.shape
    mask = (torch.arange(T, device=s_logits.device).unsqueeze(0) < lengths.unsqueeze(1)).float()
    log_p_s = F.log_softmax(s_logits / temperature, dim=-1)
    p_t = F.softmax(t_logits / temperature, dim=-1)
    kl_frame = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (temperature * temperature)
    return (kl_frame * mask).sum() / mask.sum().clamp(min=1.0)


def apply_afe_hp_tilt(pcm: torch.Tensor, prob: float = 0.35) -> torch.Tensor:
    """Random 1st-order high-pass filter simulating front-end pre-emphasis / NS spectral tilt."""
    B = pcm.size(0)
    mask = (torch.rand(B, device=pcm.device) < prob).float()
    if mask.sum() == 0:
        return pcm
    alpha = torch.empty(B, 1, device=pcm.device).uniform_(0.25, 0.85) * mask.unsqueeze(1)
    shifted = F.pad(pcm[:, :-1], (1, 0))
    hp = pcm - alpha * shifted
    rms_orig = pcm.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1.0)
    rms_hp = hp.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1.0)
    hp = hp * (rms_orig / rms_hp)
    return torch.where(mask.unsqueeze(1) > 0.5, hp, pcm).clamp(-32768.0, 32767.0)


def apply_fbank_tilt(x: torch.Tensor, prob: float = 0.35) -> torch.Tensor:
    """Random linear mel-band tilt in normalized FBank space."""
    B, _, Fdim = x.shape
    mask = (torch.rand(B, device=x.device) < prob).float()
    if mask.sum() == 0:
        return x
    ramp = torch.linspace(-1.0, 1.0, Fdim, device=x.device).view(1, 1, Fdim)
    slope = torch.empty(B, 1, 1, device=x.device).uniform_(-1.0, 1.0) * mask.view(B, 1, 1)
    return x + slope * ramp


def active_entropy_sharpen(head_logits: torch.Tensor, mask: torch.Tensor, min_top1: float = 0.72) -> torch.Tensor:
    """Mildly reduce entropy only on high-confidence non-blank frames to trim confusable tails."""
    logp = F.log_softmax(head_logits, dim=-1)
    p = logp.exp()
    p_blk = p[..., 0]
    top1_nb = p[..., 1:].max(dim=-1).values
    sel = (mask > 0.5) & (p_blk < 0.30) & (top1_nb > min_top1)
    if not sel.any():
        return head_logits.new_tensor(0.0)
    ent = -(p * logp).sum(dim=-1)
    return ent[sel].mean()


class RawPcmDualHeadDataset(Dataset):
    """Loads 16 kHz INT16 PCM shards for multi-head CTC training."""

    def __init__(self, manifest_specs: List[Tuple[Path, str, int, bool]], augment: bool = True,
                 speed_prob: float = 0.30, en_upsample: int = 3, max_samples: int = 16000 * 12):
        self.records: List[Dict] = []
        self.augment = augment
        self.speed_prob = speed_prob
        self.max_samples = max_samples
        self._fps: Dict[str, object] = {}
        skipped = 0
        counts = {"zh": 0, "en": 0}

        for base_dir, pat, rep, is_extra in manifest_specs:
            if not base_dir.exists():
                continue
            for mp in sorted(glob.glob(str(base_dir / pat))):
                with open(mp, encoding="utf-8") as f:
                    for line in f:
                        rec = json.loads(line)
                        if rec["n_samples"] > max_samples:
                            continue
                        u_toks = rec["uni448"] if "uni448" in rec else tokens_112_to_uni448(rec["tokens"])
                        if len(u_toks) < 1 or (rec["n_samples"] // 640) < len(u_toks) + 1:
                            skipped += 1
                            continue
                        lang = rec.get("lang", "zh")
                        is_en = (lang == "en") or (u_toks[0] >= UNI448_EN_START)
                        if is_en:
                            if any(not (UNI448_EN_START <= t < UNI448_EN_START + 39) for t in u_toks):
                                skipped += 1
                                continue
                            head_toks = [t - UNI448_EN_START + 1 for t in u_toks]
                        else:
                            if any(not (1 <= t < UNI448_EN_START) for t in u_toks):
                                skipped += 1
                                continue
                            head_toks = u_toks

                        r2 = {
                            "path": str(base_dir / rec["shard"]),
                            "offset": rec["offset"],
                            "n_samples": rec["n_samples"],
                            "tokens": head_toks,
                            "is_en": is_en,
                        }
                        eff_rep = rep
                        if augment and (not is_extra) and is_en:
                            eff_rep = max(eff_rep, en_upsample)
                        for _ in range(eff_rep):
                            self.records.append(r2)
                        counts["en" if is_en else "zh"] += eff_rep

        self.lengths = [int(r["n_samples"]) for r in self.records]
        print(f"[DualHeadDS] total={len(self.records)} skipped={skipped} breakdown={counts}", flush=True)

    def _read_pcm(self, full_path: str, offset: int, n_samples: int) -> np.ndarray:
        if full_path not in self._fps:
            self._fps[full_path] = open(full_path, "rb")
        fp = self._fps[full_path]
        fp.seek(offset)
        return np.frombuffer(fp.read(n_samples * 2), dtype=np.int16).copy()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        pcm = self._read_pcm(rec["path"], rec["offset"], rec["n_samples"])
        toks = rec["tokens"]
        if self.augment and self.speed_prob > 0.0 and random.random() < self.speed_prob:
            spd = random.uniform(0.86, 1.32)
            new_len = max(3200, int(len(pcm) / spd))
            if new_len <= self.max_samples and (new_len // 640) >= len(toks) + 3:
                idx_f = np.linspace(0, len(pcm) - 1, new_len, dtype=np.float32)
                pcm = np.interp(idx_f, np.arange(len(pcm), dtype=np.float32), pcm.astype(np.float32)).astype(np.int16)
        return torch.from_numpy(pcm), torch.tensor(toks, dtype=torch.long), rec["is_en"]


def collate_dual_pcm(batch):
    max_s = ((max(b[0].size(0) for b in batch) + 639) // 640) * 640
    B = len(batch)
    pcm = torch.zeros(B, max_s, dtype=torch.int16)
    s_lens = torch.zeros(B, dtype=torch.long)
    tok_list = []
    t_lens = torch.zeros(B, dtype=torch.long)
    is_en = torch.zeros(B, dtype=torch.bool)
    for i, (p, t, en_flag) in enumerate(batch):
        pcm[i, :p.size(0)] = p
        s_lens[i] = p.size(0)
        tok_list.append(t)
        t_lens[i] = t.size(0)
        is_en[i] = bool(en_flag)
    return pcm, s_lens, tok_list, t_lens, is_en


def build_val_loaders(shard_dir: Path, extra_dir: Optional[Path], batch_size: int = 64) -> Dict[str, DataLoader]:
    subsets = [
        ("aishell1", shard_dir, "zh_aishell1_eval_*.jsonl"),
        ("aishell3", shard_dir, "zh_aishell3_eval_*.jsonl"),
        ("libri_en", shard_dir, "en_libri_test_clean_eval_*.jsonl"),
        ("ali_near", shard_dir, "zh_alimeeting_near_eval_*.jsonl"),
        ("ali_far", shard_dir, "zh_alimeeting_far_eval_*.jsonl"),
    ]
    if extra_dir is not None and extra_dir.exists():
        subsets.append(("extra_eval", extra_dir, "*_eval_*.jsonl"))
    loaders = {}
    for name, bdir, pat in subsets:
        if not glob.glob(str(bdir / pat)):
            continue
        ds = RawPcmDualHeadDataset([(bdir, pat, 1, True)], augment=False, speed_prob=0.0)
        if len(ds) > 0:
            loaders[name] = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=collate_dual_pcm)
    return loaders


def compute_multihead_losses(
    s_logits: torch.Tensor,
    t_logits: Optional[torch.Tensor],
    xl: torch.Tensor,
    tok_list: List[torch.Tensor],
    t_lens: torch.Tensor,
    is_en: torch.Tensor,
    ctc_fn: nn.CTCLoss,
    kd_alpha: float,
    temp: float,
    xneg_en_w: float,
    xneg_zh_w: float,
    sharp_w: float,
    bias_align_w: float,
) -> Tuple[torch.Tensor, float, float, float]:
    B, T, _ = s_logits.shape
    dev = s_logits.device
    s_zh, s_en = slice_dual_heads(s_logits)
    t_zh, t_en = slice_dual_heads(t_logits) if t_logits is not None else (None, None)

    t_mask = (torch.arange(T, device=dev).unsqueeze(0) < xl.unsqueeze(1)).float()
    zh_idx = (~is_en).nonzero(as_tuple=False).squeeze(-1)
    en_idx = is_en.nonzero(as_tuple=False).squeeze(-1)

    total_ctc = s_logits.new_tensor(0.0)
    total_kd = s_logits.new_tensor(0.0)
    total_xneg = s_logits.new_tensor(0.0)
    total_sharp = s_logits.new_tensor(0.0)

    if zh_idx.numel() > 0:
        wz = float(zh_idx.numel()) / float(B)
        zh_toks = torch.cat([tok_list[int(i)] for i in zh_idx.tolist()]).to(dev, non_blocking=True)
        lps_zh = F.log_softmax(s_zh[zh_idx], dim=-1)
        l_ctc_z = ctc_fn(lps_zh.transpose(0, 1), zh_toks, xl[zh_idx], t_lens[zh_idx])
        if torch.isfinite(l_ctc_z):
            total_ctc = total_ctc + wz * l_ctc_z
        if t_zh is not None and kd_alpha > 0.0:
            total_kd = total_kd + wz * masked_kl_loss(s_zh[zh_idx], t_zh[zh_idx], xl[zh_idx], temperature=temp)
        if xneg_en_w > 0.0:
            en_blk_nll = -F.log_softmax(s_en[zh_idx], dim=-1)[..., 0]
            mz = t_mask[zh_idx]
            total_xneg = total_xneg + wz * xneg_en_w * ((en_blk_nll * mz).sum() / mz.sum().clamp(min=1.0))
        if sharp_w > 0.0:
            total_sharp = total_sharp + wz * sharp_w * active_entropy_sharpen(s_zh[zh_idx], t_mask[zh_idx])

    if en_idx.numel() > 0:
        we = float(en_idx.numel()) / float(B)
        en_toks = torch.cat([tok_list[int(i)] for i in en_idx.tolist()]).to(dev, non_blocking=True)
        lps_en = F.log_softmax(s_en[en_idx], dim=-1)
        l_ctc_e = ctc_fn(lps_en.transpose(0, 1), en_toks, xl[en_idx], t_lens[en_idx])
        if torch.isfinite(l_ctc_e):
            total_ctc = total_ctc + we * l_ctc_e
        if t_en is not None and kd_alpha > 0.0:
            total_kd = total_kd + we * masked_kl_loss(s_en[en_idx], t_en[en_idx], xl[en_idx], temperature=temp)
        if xneg_zh_w > 0.0:
            zh_blk_nll = -F.log_softmax(s_zh[en_idx], dim=-1)[..., 0]
            me = t_mask[en_idx]
            total_xneg = total_xneg + we * xneg_zh_w * ((zh_blk_nll * me).sum() / me.sum().clamp(min=1.0))
        if sharp_w > 0.0:
            total_sharp = total_sharp + we * sharp_w * active_entropy_sharpen(s_en[en_idx], t_mask[en_idx])

    loss_align = s_logits.new_tensor(0.0)
    if bias_align_w > 0.0:
        diff = (s_zh[..., 0] - s_en[..., 0]) * t_mask
        loss_align = bias_align_w * (diff.pow(2).sum() / t_mask.sum().clamp(min=1.0))

    loss = (1.0 - kd_alpha) * total_ctc + kd_alpha * total_kd + total_xneg + total_sharp + loss_align
    return loss, float(total_ctc.item()), float(total_kd.item()), float(total_xneg.item())


def build_codeswitch_batch(
    pcm_a: torch.Tensor,
    s_lens: torch.Tensor,
    tok_list: List[torch.Tensor],
    is_en: torch.Tensor,
    max_pairs: int = 16,
    max_half_samples: int = 16000 * 4,
):
    """Splice random ZH+EN and EN+ZH pairs on GPU with 0..240 ms pause to sharpen cross-language boundaries."""
    dev = pcm_a.device
    zh_cands = [int(i) for i in (~is_en).nonzero(as_tuple=False).squeeze(-1).tolist() if int(s_lens[int(i)]) <= max_half_samples]
    en_cands = [int(i) for i in is_en.nonzero(as_tuple=False).squeeze(-1).tolist() if int(s_lens[int(i)]) <= max_half_samples]
    n_pairs = min(max_pairs, len(zh_cands), len(en_cands))
    if n_pairs < 2:
        return None
    random.shuffle(zh_cands)
    random.shuffle(en_cands)

    waves, zh_toks_l, en_toks_l, zh_spans, en_spans = [], [], [], [], []
    max_len = 0
    for p in range(n_pairs):
        zi, ei = zh_cands[p], en_cands[p]
        lz, le = int(s_lens[zi]), int(s_lens[ei])
        gap = random.randint(0, 3840)
        gap_w = torch.randn(gap, device=dev) * random.uniform(5.0, 60.0) if gap > 0 else pcm_a.new_zeros(0)
        if p % 2 == 0:
            w = torch.cat([pcm_a[zi, :lz], gap_w, pcm_a[ei, :le]], dim=0)
            zh_spans.append((0, lz // 640))
            en_spans.append(((lz + gap) // 640, (lz + gap + le) // 640))
        else:
            w = torch.cat([pcm_a[ei, :le], gap_w, pcm_a[zi, :lz]], dim=0)
            en_spans.append((0, le // 640))
            zh_spans.append(((le + gap) // 640, (le + gap + lz) // 640))
        waves.append(w)
        zh_toks_l.append(tok_list[zi])
        en_toks_l.append(tok_list[ei])
        max_len = max(max_len, w.size(0))

    max_len = ((max_len + 639) // 640) * 640
    pcm_cs = pcm_a.new_zeros((n_pairs, max_len))
    cs_lens = torch.zeros(n_pairs, dtype=torch.long, device=dev)
    for i, w in enumerate(waves):
        pcm_cs[i, :w.size(0)] = w
        cs_lens[i] = w.size(0)
    return pcm_cs, cs_lens, zh_toks_l, en_toks_l, zh_spans, en_spans


def compute_codeswitch_loss(
    cs_logits: torch.Tensor,
    cs_xl: torch.Tensor,
    zh_toks_l: List[torch.Tensor],
    en_toks_l: List[torch.Tensor],
    zh_spans: List[Tuple[int, int]],
    en_spans: List[Tuple[int, int]],
    ctc_fn: nn.CTCLoss,
    xneg_en_w: float,
    xneg_zh_w: float,
) -> torch.Tensor:
    B, T, _ = cs_logits.shape
    dev = cs_logits.device
    cs_zh, cs_en = slice_dual_heads(cs_logits)
    lps_zh = F.log_softmax(cs_zh, dim=-1)
    lps_en = F.log_softmax(cs_en, dim=-1)

    zh_tl = torch.tensor([len(t) for t in zh_toks_l], dtype=torch.long, device=dev)
    en_tl = torch.tensor([len(t) for t in en_toks_l], dtype=torch.long, device=dev)
    l_ctc_z = ctc_fn(lps_zh.transpose(0, 1), torch.cat(zh_toks_l).to(dev, non_blocking=True), cs_xl, zh_tl)
    l_ctc_e = ctc_fn(lps_en.transpose(0, 1), torch.cat(en_toks_l).to(dev, non_blocking=True), cs_xl, en_tl)

    loss = cs_logits.new_tensor(0.0)
    if torch.isfinite(l_ctc_z):
        loss = loss + 0.5 * l_ctc_z
    if torch.isfinite(l_ctc_e):
        loss = loss + 0.5 * l_ctc_e

    m_zh = torch.zeros((B, T), device=dev)
    m_en = torch.zeros((B, T), device=dev)
    for i in range(B):
        a0, a1 = zh_spans[i]
        b0, b1 = en_spans[i]
        m_zh[i, max(0, a0):min(T, a1)] = 1.0
        m_en[i, max(0, b0):min(T, b1)] = 1.0

    loss = loss + xneg_en_w * ((-lps_en[..., 0] * m_zh).sum() / m_zh.sum().clamp(min=1.0))
    loss = loss + xneg_zh_w * ((-lps_zh[..., 0] * m_en).sum() / m_en.sum().clamp(min=1.0))
    return loss


@torch.no_grad()
def eval_subsets(model: nn.Module, val_loaders: Dict[str, DataLoader],
                 gpu_fbank: GpuXzFbank, ctc_fn: nn.CTCLoss, device: torch.device,
                 is_teacher: bool = False) -> Tuple[float, Dict[str, float]]:
    model.eval()
    per_sub = {}
    amp_ok = (device.type == "cuda")
    for name, loader in val_loaders.items():
        tot, n = 0.0, 0
        for pcm, s_lens, tok_list, tl, is_en in loader:
            pcm = pcm.to(device, non_blocking=True).float()
            s_lens = s_lens.to(device, non_blocking=True)
            tl = tl.to(device, non_blocking=True)
            is_en = is_en.to(device, non_blocking=True)
            feats = gpu_fbank(pcm)
            xl = (s_lens // 640).clamp(min=1, max=feats.size(1) // 4)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_ok):
                logits = model(feats, xl).float() if is_teacher else model(feats).float()
                _, ctc_v, _, _ = compute_multihead_losses(
                    logits, None, xl, tok_list, tl, is_en, ctc_fn,
                    kd_alpha=0.0, temp=1.0, xneg_en_w=0.0, xneg_zh_w=0.0, sharp_w=0.0, bias_align_w=0.0,
                )
            if math.isfinite(ctc_v) and ctc_v > 0.0:
                tot += ctc_v
                n += 1
        per_sub[name] = tot / max(1, n)
    avg = float(np.mean(list(per_sub.values()))) if per_sub else 0.0
    return avg, per_sub


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_ok = (device.type == "cuda")
    if amp_ok:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cmvn = np.load(str(args.shard_dir / "cmvn_stats.npz"))
    mean_q8 = cmvn["mean_q8"].astype(np.int16)
    scale_q12 = cmvn["scale_q12"].astype(np.int16)

    rir_path = args.rir_path or (args.shard_dir / "shoebox_rirs.npz")
    gpu_fbank = GpuXzFbank(str(args.tables_h), mean_q8, scale_q12).to(device).eval()
    gpu_aug = GpuAcousticAug(str(rir_path)).to(device).eval()

    train_specs = [(args.shard_dir, "*_train_*.jsonl", 1, False)]
    if args.extra_shard_dir is not None and args.extra_shard_dir.exists():
        train_specs.append((args.extra_shard_dir, "*_train_*.jsonl", args.extra_repeat, True))

    train_ds = RawPcmDualHeadDataset(train_specs, augment=True, speed_prob=0.22 if args.mode == "teacher" else 0.30)
    sampler = BucketBatchSampler(train_ds.lengths, batch_size=args.batch_size, shuffle=True, drop_last=True)
    num_w = 0 if args.smoke_test else args.workers
    train_loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=num_w,
                              persistent_workers=(num_w > 0), collate_fn=collate_dual_pcm)
    val_loaders = {} if args.smoke_test else build_val_loaders(args.shard_dir, args.extra_shard_dir, batch_size=64)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    is_teacher = (args.mode == "teacher")

    teacher = None
    if is_teacher:
        model: nn.Module = ConformerCTCTeacher(d_model=256, num_layers=12, nhead=4, vocab_size=UNI448_VOCAB_SIZE, dropout=0.1).to(device)
        cfg = None
        tag = "teacher_uni448"
    else:
        cfg = preset_tiny_uni448() if args.mode == "tiny" else preset_small_uni448()
        model = XzKwsNet(cfg).to(device)
        tag = cfg.name
        if args.teacher_ckpt and Path(args.teacher_ckpt).exists():
            teacher = ConformerCTCTeacher(d_model=256, num_layers=12, nhead=4, vocab_size=UNI448_VOCAB_SIZE, dropout=0.0).to(device)
            tck = torch.load(args.teacher_ckpt, map_location="cpu")
            teacher.load_state_dict(tck["model"])
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad_(False)
            print(f"Loaded Teacher from {args.teacher_ckpt}", flush=True)

    if args.init_from and Path(args.init_from).exists():
        src = torch.load(args.init_from, map_location="cpu")
        sd = src.get("ema", src["model"])
        dst = model.state_dict()
        loaded = 0
        for k, v in sd.items():
            if k in dst and dst[k].shape == v.shape:
                dst[k].copy_(v)
                loaded += 1
        print(f"Warm-loaded {loaded} tensors into {tag} from {args.init_from}", flush=True)

    ema = None if is_teacher else ModelEMA(model, decay=0.998)
    steps_per_ep = 3 if args.smoke_test else min(args.steps_per_epoch, len(train_loader))
    total_steps = args.epochs * steps_per_ep
    warmup = min(400, max(1, total_steps // 10))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / float(warmup) if s < warmup else 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup))))
    )
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    b_noise = max(4, args.batch_size // 10)
    qat_start = max(1, args.epochs - args.qat_epochs + 1)
    kd_end_ep = max(1, qat_start - 1)
    qat_active = False
    best_val = 1e9

    for ep in range(1, args.epochs + 1):
        if (not is_teacher) and ep >= qat_start and not qat_active and not args.smoke_test:
            model.enable_qat(True)
            ema.ema.enable_qat(True)
            qat_active = True
            print(f"=== [{tag}] Enabled QAT at epoch {ep}/{args.epochs} ===", flush=True)

        ep_kd = 0.0
        if (not is_teacher) and teacher is not None and ep <= kd_end_ep:
            ep_kd = args.kd_alpha * (1.0 - float(ep - 1) / float(max(1, kd_end_ep)))

        model.train()
        t0 = time.time()
        sum_ctc = sum_kd = sum_xneg = sum_cs = 0.0
        n_st = 0

        for bi, (pcm, s_lens, tok_list, tl, is_en) in enumerate(train_loader):
            if bi >= steps_per_ep:
                break
            pcm = pcm.to(device, non_blocking=True).float()
            s_lens = s_lens.to(device, non_blocking=True)
            tl = tl.to(device, non_blocking=True)
            is_en = is_en.to(device, non_blocking=True)

            pcm_c, pcm_a = gpu_aug.augment_dual(pcm, s_lens, is_en=is_en)
            if not is_teacher:
                pcm_a = apply_afe_hp_tilt(pcm_a, prob=0.35)

            cs_pack = None if (is_teacher or args.cs_weight <= 0.0) else build_codeswitch_batch(pcm_a, s_lens, tok_list, is_en, max_pairs=args.cs_pairs)

            xc = gpu_fbank(pcm_c) if (ep_kd > 0.0 or is_teacher) else None
            xa = gpu_fbank(pcm_a) if not is_teacher else xc
            if not is_teacher:
                xa = apply_fbank_tilt(xa, prob=0.35)
            xl = (s_lens // 640).clamp(min=1, max=xa.size(1) // 4)
            del pcm, pcm_c, pcm_a

            xa_spec = spec_augment(xa, freq_masks=2, max_f=4 if qat_active else 5, time_masks=2, max_t=16 if qat_active else 18)

            t_logits = None
            if ep_kd > 0.0 and teacher is not None and xc is not None:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_ok):
                    t_logits = teacher(xc, xl).float()
                del xc

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_ok):
                if is_teacher:
                    s_logits = model(xa_spec, xl).float()
                    loss, ctc_v, kd_v, xneg_v = compute_multihead_losses(
                        s_logits, None, xl, tok_list, tl, is_en, ctc,
                        kd_alpha=0.0, temp=1.0, xneg_en_w=0.35, xneg_zh_w=0.25, sharp_w=0.0, bias_align_w=0.01,
                    )
                    cs_v = 0.0
                else:
                    n_len_noise = min(24000, xa_spec.size(1) * 160)
                    xn = gpu_fbank(gpu_aug.sample_pure_noise_batch(b_noise, n_len_noise, device))
                    B_sp, T_sp = xa_spec.size(0), xa_spec.size(1)
                    xn_pad = F.pad(xn, (0, 0, 0, T_sp - xn.size(1))) if xn.size(1) < T_sp else xn[:, :T_sp]
                    s_all = model(torch.cat([xa_spec, xn_pad], dim=0)).float()
                    s_logits = s_all[:B_sp]
                    sn_logits = s_all[B_sp:, :max(1, xn.size(1) // 4)]

                    loss_sp, ctc_v, kd_v, xneg_v = compute_multihead_losses(
                        s_logits, t_logits, xl, tok_list, tl, is_en, ctc,
                        kd_alpha=ep_kd, temp=args.temp,
                        xneg_en_w=args.xneg_en_weight, xneg_zh_w=args.xneg_zh_weight,
                        sharp_w=args.sharp_weight, bias_align_w=0.01,
                    )
                    sn_zh, sn_en = slice_dual_heads(sn_logits)
                    loss_nblk = 0.5 * (-F.log_softmax(sn_zh, dim=-1)[..., 0].mean() - F.log_softmax(sn_en, dim=-1)[..., 0].mean())
                    loss = loss_sp + args.noise_blk_weight * loss_nblk

                    cs_v = 0.0
                    if cs_pack is not None:
                        pcm_cs, cs_lens, zh_tl_cs, en_tl_cs, zh_sp, en_sp = cs_pack
                        x_cs = spec_augment(apply_fbank_tilt(gpu_fbank(pcm_cs), prob=0.25), freq_masks=1, max_f=4, time_masks=1, max_t=12)
                        cs_xl = (cs_lens // 640).clamp(min=1, max=x_cs.size(1) // 4)
                        loss_cs = compute_codeswitch_loss(
                            model(x_cs).float(), cs_xl, zh_tl_cs, en_tl_cs, zh_sp, en_sp, ctc,
                            xneg_en_w=args.xneg_en_weight, xneg_zh_w=args.xneg_zh_weight,
                        )
                        if torch.isfinite(loss_cs):
                            loss = loss + args.cs_weight * loss_cs
                            cs_v = float(loss_cs.item())

            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update(model)

            sum_ctc += ctc_v
            sum_kd += kd_v
            sum_xneg += xneg_v
            sum_cs += cs_v
            n_st += 1
            if bi == 9 or (bi + 1) % 450 == 0 or args.smoke_test:
                print(f"  [{tag} Ep {ep:02d} {bi + 1:4d}/{steps_per_ep}] ctc={sum_ctc / n_st:.4f} kd={sum_kd / n_st:.4f} "
                      f"xneg={sum_xneg / n_st:.4f} cs={sum_cs / n_st:.4f} lr={sched.get_last_lr()[0]:.2e} ({time.time() - t0:.1f}s)", flush=True)

        if args.smoke_test:
            if not is_teacher:
                out_tmp = str(save_dir / f"{tag}_smoke.xzwk")
                blob = export_xzwk(ema.ema, out_tmp, mean_q8, scale_q12)
                print(f"Smoke test exported {out_tmp} ({len(blob) / 1024:.1f} KB)", flush=True)
            return

        eval_model = model if is_teacher else ema.ema
        val_avg, per_sub = eval_subsets(eval_model, val_loaders, gpu_fbank, ctc, device, is_teacher=is_teacher)
        sub_str = " ".join(f"{k}={v:.3f}" for k, v in per_sub.items())
        print(f"[{tag} Ep {ep:02d}/{args.epochs}] val={val_avg:.4f} ({sub_str}) ({time.time() - t0:.1f}s)", flush=True)

        ck = {"epoch": ep, "model": model.state_dict(), "val_ctc": val_avg, "per_sub": per_sub}
        if ema is not None:
            ck["ema"] = ema.ema.state_dict()
            ck["cfg"] = cfg.__dict__
            export_xzwk(ema.ema, str(save_dir / f"{tag}_ep{ep:02d}.xzwk"), mean_q8, scale_q12)
        torch.save(ck, save_dir / "last.pt")
        if val_avg < best_val:
            best_val = val_avg
            torch.save(ck, save_dir / "best.pt")
            if ema is not None:
                export_xzwk(ema.ema, str(save_dir / f"{tag}_best.xzwk"), mean_q8, scale_q12)


def main():
    ap = argparse.ArgumentParser(description="Train xiaozhi-wake Uni448 teacher or tiny/small INT8 student.")
    ap.add_argument("--mode", choices=["teacher", "small", "tiny"], required=True)
    ap.add_argument("--shard-dir", type=Path, required=True, help="Directory containing PCM shards + cmvn_stats.npz")
    ap.add_argument("--extra-shard-dir", type=Path, default=None, help="Optional extra domain-adaptation shard dir")
    ap.add_argument("--extra-repeat", type=int, default=4, help="Repeat weight for extra domain-adaptation shards")
    ap.add_argument("--rir-path", type=Path, default=None, help="Path to shoebox_rirs.npz (default: <shard-dir>/shoebox_rirs.npz)")
    ap.add_argument("--tables-h", type=Path, default=REPO_ROOT / "src" / "xz_wake_fbank_tables.h")
    ap.add_argument("--teacher-ckpt", type=Path, default=None, help="Teacher checkpoint for knowledge distillation")
    ap.add_argument("--init-from", type=Path, default=None, help="Optional warm-start checkpoint")
    ap.add_argument("--save-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--qat-epochs", type=int, default=4)
    ap.add_argument("--steps-per-epoch", type=int, default=1800)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--kd-alpha", type=float, default=0.35)
    ap.add_argument("--temp", type=float, default=1.4)
    ap.add_argument("--xneg-en-weight", type=float, default=0.85)
    ap.add_argument("--xneg-zh-weight", type=float, default=0.50)
    ap.add_argument("--noise-blk-weight", type=float, default=0.25)
    ap.add_argument("--sharp-weight", type=float, default=0.05)
    ap.add_argument("--cs-weight", type=float, default=0.35)
    ap.add_argument("--cs-pairs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
