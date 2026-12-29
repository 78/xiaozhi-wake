"""
Stream open-source speech corpora into binary 16 kHz INT16 PCM shards + JSONL manifests,
generate synthetic Shoebox Room Impulse Responses (RIRs), and compute bit-exact CMVN stats.

Supported public corpora:
  - LibriSpeech (OpenSLR SLR12, CC BY 4.0): dev-clean, test-clean, train-clean-100, train-clean-360
  - AISHELL-1   (OpenSLR SLR33, Apache-2.0): standard OpenSLR tgz or ModelScope zip layout
  - AISHELL-3   (OpenSLR SLR93, Apache-2.0): prosody.txt gold pinyin + 44.1 kHz -> 16 kHz wavs
"""
from __future__ import annotations
import argparse
import io
import json
import math
import os
import random
import re
import sys
import tarfile
import zipfile
from math import gcd
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from xz_g2p import text_to_phoneme_ids, pinyin_list_to_ids  # noqa: E402
from xz_gpu_dsp import GpuXzFbank  # noqa: E402


class ShardWriter:
    def __init__(self, shard_dir: Path, prefix: str, max_bytes: int = 512 * 1024 * 1024):
        self.shard_dir = shard_dir
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.max_bytes = max_bytes
        self.idx = 0
        self.cur_bytes = 0
        self.pcm_fp = None
        self.meta_fp = None
        self.utts = 0
        self.samples = 0
        self._open_next()

    def _open_next(self):
        if self.pcm_fp:
            self.pcm_fp.close()
            self.meta_fp.close()
        self.shard_name = f"{self.prefix}_{self.idx:03d}.pcm"
        self.pcm_fp = open(self.shard_dir / self.shard_name, "wb")
        self.meta_fp = open(self.shard_dir / f"{self.prefix}_{self.idx:03d}.jsonl", "w", encoding="utf-8")
        self.cur_bytes = 0
        self.idx += 1

    def write(self, pcm_i16: np.ndarray, toks: List[int], lang: str, split: str, text: str):
        if len(pcm_i16) < 6400 or len(pcm_i16) > 16000 * 18:
            return
        if (len(pcm_i16) // 640) < len(toks) + 2:
            return
        raw = np.ascontiguousarray(pcm_i16, dtype=np.int16).tobytes()
        if self.cur_bytes + len(raw) > self.max_bytes and self.cur_bytes > 0:
            self._open_next()
        off = self.cur_bytes
        self.pcm_fp.write(raw)
        self.cur_bytes += len(raw)
        rec = {
            "shard": self.shard_name,
            "offset": off,
            "n_samples": int(len(pcm_i16)),
            "tokens": toks,
            "lang": lang,
            "split": split,
            "text": text,
        }
        self.meta_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.utts += 1
        self.samples += len(pcm_i16)

    def close(self) -> Tuple[int, float]:
        if self.pcm_fp:
            self.pcm_fp.close()
            self.meta_fp.close()
            self.pcm_fp = None
            self.meta_fp = None
        return self.utts, self.samples / 16000.0 / 3600.0


def decode_audio_bytes(raw_bytes: bytes) -> Optional[np.ndarray]:
    try:
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="int16")
        if data.ndim > 1:
            data = data[:, 0]
        if sr != 16000:
            g = gcd(sr, 16000)
            y = resample_poly(data.astype(np.float32), 16000 // g, sr // g)
            data = np.clip(np.round(y), -32768, 32767).astype(np.int16)
        return np.ascontiguousarray(data, dtype=np.int16)
    except Exception:
        return None


def prep_aishell1(raw_dir: Path, shard_dir: Path):
    done_flag = shard_dir / ".done_aishell1"
    if done_flag.exists():
        print("[aishell1] Already packed.")
        return
    src = raw_dir / "aishell1"
    if not (src / "speech_asr_aishell_trainsets.zip").exists():
        print("[aishell1] ModelScope zip archive not found under raw_dir/aishell1, skipping.")
        return

    for split, zname, cname, prefix in [
        ("train", "speech_asr_aishell_trainsets.zip", "speech_asr_aishell_trainsets.csv", "zh_aishell1_train"),
        ("dev", "speech_asr_aishell_devsets.zip", "speech_asr_aishell_devsets.csv", "zh_aishell1_dev"),
        ("test", "speech_asr_aishell_testsets.zip", "speech_asr_aishell_testsets.csv", "zh_aishell1_eval"),
    ]:
        zp = src / zname
        cp = src / cname
        if not zp.exists() or not cp.exists():
            continue
        txt_map: Dict[str, str] = {}
        with open(cp, encoding="utf-8", errors="ignore") as f:
            f.readline()
            for line in f:
                parts = line.strip().split(",", 1)
                if len(parts) != 2:
                    continue
                rel = parts[0].strip().strip('"')
                txt = parts[1].strip().strip('"').replace(" ", "")
                if txt:
                    txt_map[rel] = txt
                    txt_map[os.path.basename(rel)] = txt

        print(f"[aishell1/{split}] Streaming {zname} ({len(txt_map) // 2} transcripts)...", flush=True)
        sw = ShardWriter(shard_dir, prefix)
        with zipfile.ZipFile(zp, "r") as zf:
            for info in zf.infolist():
                if not info.filename.endswith(".wav"):
                    continue
                txt = txt_map.get(info.filename) or txt_map.get(os.path.basename(info.filename))
                if not txt:
                    continue
                toks = text_to_phoneme_ids(txt, lang_hint="zh")
                if len(toks) < 2 or len(toks) > 120:
                    continue
                pcm = decode_audio_bytes(zf.read(info))
                if pcm is not None:
                    sw.write(pcm, toks, "zh", split, txt)
        u, h = sw.close()
        print(f"[aishell1/{split}] Packed {u} utts = {h:.2f} hours", flush=True)
    done_flag.touch()


def prep_librispeech(raw_dir: Path, shard_dir: Path, subset: str):
    tag = subset.replace("-", "_")
    done_flag = shard_dir / f".done_libri_{tag}"
    if done_flag.exists():
        print(f"[libri_{tag}] Already packed.")
        return
    tgz = raw_dir / "librispeech" / f"{subset}.tar.gz"
    if not tgz.exists():
        tgz = raw_dir / f"librispeech_{tag}.tar.gz"
    if not tgz.exists():
        print(f"[libri_{tag}] Archive not found, skipping.")
        return

    if "train" in subset:
        split, prefix = "train", f"en_libri_{tag}_train"
    elif "dev" in subset:
        split, prefix = "dev", f"en_libri_{tag}_dev"
    else:
        split, prefix = "eval", f"en_libri_{tag}_eval"

    print(f"[libri_{tag}] Streaming {tgz.name}...", flush=True)
    txt_map: Dict[str, str] = {}
    pending_flacs: Dict[str, List[Tuple[str, bytes]]] = {}
    sw = ShardWriter(shard_dir, prefix)

    with tarfile.open(tgz, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            bn = os.path.basename(m.name)
            chapter = os.path.dirname(m.name)
            if bn.endswith(".trans.txt"):
                content = tf.extractfile(m).read().decode("utf-8", errors="ignore")
                for line in content.splitlines():
                    parts = line.strip().split(" ", 1)
                    if len(parts) == 2:
                        txt_map[parts[0]] = parts[1].lower()
                if chapter in pending_flacs:
                    for uid, raw in pending_flacs.pop(chapter):
                        txt = txt_map.get(uid)
                        if not txt:
                            continue
                        toks = text_to_phoneme_ids(txt, lang_hint="en")
                        if 2 <= len(toks) <= 260:
                            pcm = decode_audio_bytes(raw)
                            if pcm is not None:
                                sw.write(pcm, toks, "en", split, txt)
            elif bn.endswith(".flac"):
                uid = os.path.splitext(bn)[0]
                raw = tf.extractfile(m).read()
                txt = txt_map.get(uid)
                if txt:
                    toks = text_to_phoneme_ids(txt, lang_hint="en")
                    if 2 <= len(toks) <= 260:
                        pcm = decode_audio_bytes(raw)
                        if pcm is not None:
                            sw.write(pcm, toks, "en", split, txt)
                else:
                    pending_flacs.setdefault(chapter, []).append((uid, raw))

    for flist in pending_flacs.values():
        for uid, raw in flist:
            txt = txt_map.get(uid)
            if txt:
                toks = text_to_phoneme_ids(txt, lang_hint="en")
                if 2 <= len(toks) <= 260:
                    pcm = decode_audio_bytes(raw)
                    if pcm is not None:
                        sw.write(pcm, toks, "en", split, txt)

    u, h = sw.close()
    print(f"[libri_{tag}] Packed {u} utts = {h:.2f} hours", flush=True)
    if u > 0:
        done_flag.touch()


def prep_aishell3(raw_dir: Path, shard_dir: Path):
    done_flag = shard_dir / ".done_aishell3"
    if done_flag.exists():
        print("[aishell3] Already packed.")
        return
    zp = raw_dir / "aishell3" / "aishell3.zip"
    if not zp.exists():
        print("[aishell3] Archive not found under raw_dir/aishell3/aishell3.zip, skipping.")
        return

    print("[aishell3] Streaming aishell3.zip (prosody.txt gold pinyin, 44.1 kHz -> 16 kHz)...", flush=True)
    pinyin_map: Dict[str, Tuple[str, str]] = {}
    with zipfile.ZipFile(zp, "r") as zf:
        for info in zf.infolist():
            if info.filename.endswith("prosody.txt"):
                lines = zf.read(info).decode("utf-8", errors="ignore").splitlines()
                cur_uid = None
                cur_txt = ""
                for line in lines:
                    if not line.strip():
                        continue
                    if not line[0].isspace() and "\t" in line:
                        parts = line.split("\t", 1)
                        cur_uid = parts[0].strip()
                        cur_txt = re.sub(r"#[0-9]", "", parts[1].strip())
                    elif cur_uid is not None:
                        py_str = line.strip()
                        if py_str:
                            pinyin_map[f"{cur_uid}.wav"] = (py_str, cur_txt)
                        cur_uid = None

        print(f"[aishell3] Parsed {len(pinyin_map)} gold pinyin entries", flush=True)
        sw_tr = ShardWriter(shard_dir, "zh_aishell3_train")
        sw_ev = ShardWriter(shard_dir, "zh_aishell3_eval")
        for info in zf.infolist():
            if not info.filename.endswith(".wav"):
                continue
            bn = os.path.basename(info.filename)
            item = pinyin_map.get(bn)
            if not item:
                continue
            py_str, chars = item
            toks = pinyin_list_to_ids(py_str)
            if len(toks) < 2 or len(toks) > 160:
                continue
            pcm = decode_audio_bytes(zf.read(info))
            if pcm is not None:
                is_eval = (hash(bn[:7]) % 30 == 0)
                (sw_ev if is_eval else sw_tr).write(pcm, toks, "zh", "eval" if is_eval else "train", chars)
        u1, h1 = sw_tr.close()
        u2, h2 = sw_ev.close()
    print(f"[aishell3] Packed train={u1} ({h1:.2f}h), eval={u2} ({h2:.2f}h)", flush=True)
    if u1 > 0:
        done_flag.touch()


def generate_shoebox_rirs(out_npz: Path, num_rirs: int = 400, sr: int = 16000):
    """Generate synthetic Shoebox Image-Source room impulse responses (0.3-4.5 m, RT60 0.15-0.75 s)."""
    if out_npz.exists():
        print(f"[RIR] Already exists: {out_npz}")
        return
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    c = 343.0
    max_len = int(0.5 * sr)
    rirs = np.zeros((num_rirs, max_len), dtype=np.float32)

    for idx in range(num_rirs):
        Lx = rng.uniform(2.5, 8.0)
        Ly = rng.uniform(2.5, 7.0)
        Lz = rng.uniform(2.4, 3.8)
        rt60 = rng.uniform(0.15, 0.75)
        vol = Lx * Ly * Lz
        surf = 2 * (Lx * Ly + Lx * Lz + Ly * Lz)
        alpha = min(0.92, max(0.08, 0.161 * vol / (surf * rt60)))
        beta = math.sqrt(max(0.01, 1.0 - alpha))

        mx, my, mz = rng.uniform(0.3, Lx - 0.3), rng.uniform(0.3, Ly - 0.3), rng.uniform(0.5, 1.8)
        dist = rng.uniform(0.3, min(4.0, math.hypot(Lx, Ly) * 0.6))
        ang = rng.uniform(0, 2 * math.pi)
        sx = np.clip(mx + dist * math.cos(ang), 0.2, Lx - 0.2)
        sy = np.clip(my + dist * math.sin(ang), 0.2, Ly - 0.2)
        sz = rng.uniform(0.8, 1.8)

        h = np.zeros(max_len, dtype=np.float64)
        for nx in range(-4, 5):
            px = (2 * (nx // 2) * Lx + sx) if (nx % 2 == 0) else (2 * ((nx + 1) // 2) * Lx - sx)
            for ny in range(-4, 5):
                py = (2 * (ny // 2) * Ly + sy) if (ny % 2 == 0) else (2 * ((ny + 1) // 2) * Ly - sy)
                for nz in range(-3, 4):
                    pz = (2 * (nz // 2) * Lz + sz) if (nz % 2 == 0) else (2 * ((nz + 1) // 2) * Lz - sz)
                    d = math.sqrt((px - mx) ** 2 + (py - my) ** 2 + (pz - mz) ** 2)
                    samp = int(round(d / c * sr))
                    if 0 <= samp < max_len:
                        order = abs(nx) + abs(ny) + abs(nz)
                        h[samp] += (beta ** order) / max(d, 0.2)

        t = np.arange(max_len, dtype=np.float64) / sr
        direct_idx = int(np.argmax(np.abs(h)))
        tail = rng.standard_normal(max_len) * np.exp(-6.9078 * np.maximum(t - direct_idx / sr, 0.0) / rt60)
        tail[:direct_idx + int(0.015 * sr)] = 0.0
        h += tail * (np.max(np.abs(h)) * rng.uniform(0.02, 0.08))

        peak = int(np.argmax(np.abs(h)))
        h_aligned = np.zeros(max_len, dtype=np.float32)
        h_aligned[:max_len - peak] = h[peak:].astype(np.float32)
        h_aligned /= (np.linalg.norm(h_aligned) + 1e-8)
        rirs[idx] = h_aligned

    np.savez_compressed(out_npz, rirs=rirs)
    print(f"[RIR] Generated {num_rirs} synthetic Shoebox RIRs -> {out_npz}", flush=True)


@torch.no_grad()
def compute_cmvn_stats(shard_dir: Path, tables_h: Path, max_utts: int = 8000):
    """Compute bit-exact Q8 mean and Q12 scale using GpuXzFbank (zero C compiler needed)."""
    manifests = sorted(shard_dir.glob("*_train_*.jsonl"))
    if not manifests:
        print("[CMVN] No train shards found; skipping CMVN calculation.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    zero_mean = np.zeros(40, dtype=np.int16)
    unit_scale = np.full(40, 4096, dtype=np.int16)
    fbank = GpuXzFbank(str(tables_h), zero_mean, unit_scale).to(device).eval()

    rng = random.Random(42)
    sum_x = np.zeros(40, dtype=np.float64)
    sum_x2 = np.zeros(40, dtype=np.float64)
    total_frames = 0
    seen = 0

    for mp in manifests:
        with open(mp, encoding="utf-8") as f:
            lines = f.readlines()
        rng.shuffle(lines)
        fp_cache: Dict[str, object] = {}
        for line in lines[: max(1, max_utts // len(manifests))]:
            rec = json.loads(line)
            sp = str(shard_dir / rec["shard"])
            if sp not in fp_cache:
                fp_cache[sp] = open(sp, "rb")
            fp = fp_cache[sp]
            fp.seek(rec["offset"])
            pcm = np.frombuffer(fp.read(rec["n_samples"] * 2), dtype=np.int16).copy()
            x = torch.from_numpy(pcm).to(device=device, dtype=torch.float32).unsqueeze(0)
            n_frames = x.size(1) // 160
            if n_frames <= 0:
                continue
            xp = torch.nn.functional.pad(x[:, :n_frames * 160], (240, 0))
            y = xp.clone()
            y[:, 1:] = xp[:, 1:] - fbank.preemph * xp[:, :-1]
            frames = y.unfold(dimension=1, size=400, step=160)
            frame_peak = frames.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
            bfp_shift = torch.clamp(torch.floor(14.0 - torch.log2(frame_peak)), min=-1.0, max=14.0)
            re_f = torch.matmul(frames, fbank.dft_re)
            im_f = torch.matmul(frames, fbank.dft_im)
            power = re_f * re_f + im_f * im_f + torch.pow(2.0, 18.0 - 2.0 * bfp_shift) * 0.16
            mel_e = torch.matmul(power, fbank.mel_mat)
            l2 = torch.where(mel_e > 8.0, torch.log2(mel_e.clamp(min=8.0)) - 3.0, torch.zeros_like(mel_e))
            raw_q8 = (l2 * 256.0).squeeze(0).cpu().numpy().astype(np.float64)
            sum_x += raw_q8.sum(axis=0)
            sum_x2 += (raw_q8 * raw_q8).sum(axis=0)
            total_frames += raw_q8.shape[0]
            seen += 1
        for fp in fp_cache.values():
            fp.close()

    mean_q8 = sum_x / max(total_frames, 1)
    std_q8 = np.sqrt(np.maximum(sum_x2 / max(total_frames, 1) - mean_q8 ** 2, 100.0))
    scale_q12 = np.clip(np.round((32.0 / std_q8) * 4096.0), 32, 16384).astype(np.int16)
    mean_q8_i16 = np.round(mean_q8).astype(np.int16)

    out_path = shard_dir / "cmvn_stats.npz"
    np.savez(out_path, mean_q8=mean_q8_i16, scale_q12=scale_q12, total_frames=total_frames, utts=seen)
    print(f"[CMVN] Computed on {seen} utts ({total_frames} frames) -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Prepare PCM shards, synthetic RIRs, and CMVN stats.")
    ap.add_argument("--raw-dir", type=Path, required=True, help="Directory holding downloaded archives")
    ap.add_argument("--shard-dir", type=Path, required=True, help="Output directory for PCM shards & cmvn_stats.npz")
    ap.add_argument("--rir-path", type=Path, default=None, help="Output path for shoebox_rirs.npz (default: <shard-dir>/shoebox_rirs.npz)")
    ap.add_argument("--tables-h", type=Path, default=REPO_ROOT / "src" / "xz_wake_fbank_tables.h", help="Path to xz_wake_fbank_tables.h")
    ap.add_argument("--num-rirs", type=int, default=400)
    args = ap.parse_args()

    rir_path = args.rir_path or (args.shard_dir / "shoebox_rirs.npz")
    generate_shoebox_rirs(rir_path, num_rirs=args.num_rirs)
    prep_aishell1(args.raw_dir, args.shard_dir)
    for subset in ("dev-clean", "test-clean", "train-clean-100", "train-clean-360"):
        prep_librispeech(args.raw_dir, args.shard_dir, subset)
    prep_aishell3(args.raw_dir, args.shard_dir)
    compute_cmvn_stats(args.shard_dir, args.tables_h)


if __name__ == "__main__":
    main()
