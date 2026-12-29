"""
Parse AliMeeting (OpenSLR SLR119, CC BY-SA 4.0) TextGrids and audio into 16 kHz INT16 PCM shards.
"""
from __future__ import annotations
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

from xz_g2p import text_to_phoneme_ids  # noqa: E402


def parse_textgrid_tiers(tg_path: Path) -> List[List[Tuple[float, float, str]]]:
    txt = tg_path.read_text(encoding="utf-8", errors="ignore")
    parts = re.split(r"\n\s*item\s*\[\d+\]\s*:", txt)
    tier_blocks = parts[1:] if len(parts) > 1 else [txt]
    pat = re.compile(
        r"xmin\s*=\s*([0-9.]+)\s+xmax\s*=\s*([0-9.]+)\s+text\s*=\s*\"([^\"]*)\"",
        re.MULTILINE,
    )
    tiers: List[List[Tuple[float, float, str]]] = []
    for blk in tier_blocks:
        ivs: List[Tuple[float, float, str]] = []
        for m in pat.finditer(blk):
            s, e, t = float(m.group(1)), float(m.group(2)), m.group(3).strip()
            if e > s and t:
                ivs.append((s, e, t))
        if ivs:
            tiers.append(ivs)
    return tiers


def filter_non_overlapping(tiers: List[List[Tuple[float, float, str]]],
                           max_overlap_ratio: float = 0.25) -> List[Tuple[float, float, str]]:
    out: List[Tuple[float, float, str]] = []
    for ti, ivs in enumerate(tiers):
        others = [iv for oj, oivs in enumerate(tiers) if oj != ti for iv in oivs]
        for s, e, t in ivs:
            dur = e - s
            if dur < 0.45 or dur > 14.0:
                continue
            clean = re.sub(r"[^\u4e00-\u9fffA-Za-z]", "", t)
            if len(clean) < 2:
                continue
            if others and max_overlap_ratio < 1.0:
                ov = 0.0
                for os_, oe_, _ in others:
                    if oe_ <= s or os_ >= e:
                        continue
                    ov += min(e, oe_) - max(s, os_)
                    if ov / dur > max_overlap_ratio:
                        break
                if ov / dur > max_overlap_ratio:
                    continue
            out.append((s, e, clean))
    out.sort(key=lambda x: x[0])
    return out


def extract_if_ready(raw_dir: Path, extract_dir: Path, tar_name: str, sub_name: str) -> Optional[Path]:
    tp = raw_dir / tar_name
    if not tp.exists():
        print(f"[AliMeeting] {tar_name} not found under {raw_dir}, skipping.", flush=True)
        return None
    out = extract_dir / sub_name
    marker = out / ".extracted"
    if not marker.exists():
        out.mkdir(parents=True, exist_ok=True)
        print(f"[AliMeeting] Extracting {tar_name} -> {out} ...", flush=True)
        subprocess.run(["tar", "-xzf", str(tp), "-C", str(out)], check=True)
        marker.touch()
    return out


def pack_alimeeting_dir(audio_root: Path, tg_root: Path, shard_dir: Path, prefix: str, split: str,
                        is_far: bool, max_shard_bytes: int = 512 * 1024 * 1024):
    done_flag = shard_dir / f".done_{prefix}"
    if done_flag.exists():
        print(f"[{prefix}] Already packed.", flush=True)
        return

    wav_exact: Dict[str, Path] = {}
    wav_prefix2: Dict[str, Path] = {}
    for w in sorted(audio_root.rglob("*.wav")):
        wav_exact[w.stem] = w
        parts = w.stem.split("_")
        if len(parts) >= 2:
            wav_prefix2.setdefault("_".join(parts[:2]), w)

    tgs = sorted(tg_root.rglob("*.TextGrid"))
    print(f"[{prefix}] Found {len(tgs)} TextGrids, {len(wav_exact)} wavs (is_far={is_far})", flush=True)
    if not tgs:
        return

    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_idx = 0
    cur_bytes = 0
    pcm_fp = None
    meta_fp = None
    total_utts = 0
    total_samples = 0
    skipped_unmatched = 0

    def open_next():
        nonlocal shard_idx, cur_bytes, pcm_fp, meta_fp
        if pcm_fp:
            pcm_fp.close()
            meta_fp.close()
        pcm_fp = open(shard_dir / f"{prefix}_{shard_idx:03d}.pcm", "wb")
        meta_fp = open(shard_dir / f"{prefix}_{shard_idx:03d}.jsonl", "w", encoding="utf-8")
        cur_bytes = 0
        shard_idx += 1

    open_next()
    for tgi, tg in enumerate(tgs):
        if is_far:
            key2 = "_".join(tg.stem.split("_")[:2])
            wp = wav_exact.get(tg.stem) or wav_prefix2.get(key2)
        else:
            wp = wav_exact.get(tg.stem)
        if wp is None:
            skipped_unmatched += 1
            continue

        tiers = parse_textgrid_tiers(tg)
        segs = filter_non_overlapping(tiers, max_overlap_ratio=0.20 if is_far else 1.0)
        if not segs:
            continue

        try:
            data, sr = sf.read(str(wp), dtype="int16")
            if sr != 16000:
                continue
            if data.ndim > 1:
                data = data[:, 0]
        except Exception:
            continue

        for s, e, txt in segs:
            toks = text_to_phoneme_ids(txt, lang_hint="zh")
            if len(toks) < 2 or len(toks) > 120:
                continue
            i0 = max(0, int(s * 16000))
            i1 = min(len(data), int(e * 16000))
            seg_pcm = np.ascontiguousarray(data[i0:i1], dtype=np.int16)
            if len(seg_pcm) < 6400 or (len(seg_pcm) // 640) < len(toks) + 2:
                continue
            rms = float(np.sqrt(np.mean((seg_pcm.astype(np.float32) / 32768.0) ** 2)))
            if rms < 0.0005:
                continue
            raw = seg_pcm.tobytes()
            if cur_bytes + len(raw) > max_shard_bytes and cur_bytes > 0:
                open_next()
            offset = cur_bytes
            pcm_fp.write(raw)
            cur_bytes += len(raw)
            rec = {
                "shard": f"{prefix}_{shard_idx - 1:03d}.pcm",
                "offset": offset,
                "n_samples": int(len(seg_pcm)),
                "tokens": toks,
                "lang": "zh",
                "split": split,
                "text": txt,
            }
            meta_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            total_utts += 1
            total_samples += len(seg_pcm)

        if (tgi + 1) % 50 == 0:
            print(f"  [{prefix}] {tgi + 1}/{len(tgs)} TextGrids -> {total_utts} utts ({total_samples / 16000 / 3600:.2f}h)", flush=True)

    if pcm_fp:
        pcm_fp.close()
        meta_fp.close()
    print(f"[{prefix}] Done: {total_utts} utts, {total_samples / 16000.0 / 3600.0:.2f} hours (unmatched={skipped_unmatched}).", flush=True)
    if total_utts > 0:
        done_flag.touch()


def find_sub(root: Path, keyword: str) -> Optional[Path]:
    for d in sorted(root.rglob("*")):
        if d.is_dir() and keyword in d.name.lower() and (d / "audio_dir").is_dir():
            return d
    if (root / "audio_dir").is_dir():
        return root
    for d in sorted(root.rglob("audio_dir")):
        if d.is_dir():
            return d.parent
    return None


def main():
    ap = argparse.ArgumentParser(description="Pack AliMeeting archives into PCM shards.")
    ap.add_argument("--raw-dir", type=Path, required=True, help="Directory holding Eval_Ali.tar.gz / Train_Ali_*.tar.gz")
    ap.add_argument("--extract-dir", type=Path, required=True, help="Temporary extraction directory")
    ap.add_argument("--shard-dir", type=Path, required=True, help="Output shard directory")
    args = ap.parse_args()

    ev = extract_if_ready(args.raw_dir, args.extract_dir, "Eval_Ali.tar.gz", "eval")
    if ev:
        ev_far = find_sub(ev, "far")
        ev_near = find_sub(ev, "near")
        if ev_far:
            pack_alimeeting_dir(ev_far / "audio_dir", ev_far / "textgrid_dir", args.shard_dir, "zh_alimeeting_far_eval", "eval", is_far=True)
        if ev_near:
            pack_alimeeting_dir(ev_near / "audio_dir", ev_near / "textgrid_dir", args.shard_dir, "zh_alimeeting_near_eval", "eval", is_far=False)

    tr_near = extract_if_ready(args.raw_dir, args.extract_dir, "Train_Ali_near.tar.gz", "train_near")
    if tr_near:
        sub = find_sub(tr_near, "near") or tr_near
        pack_alimeeting_dir(sub / "audio_dir", sub / "textgrid_dir", args.shard_dir, "zh_alimeeting_near_train", "train", is_far=False)

    tr_far = extract_if_ready(args.raw_dir, args.extract_dir, "Train_Ali_far.tar.gz", "train_far")
    if tr_far:
        sub = find_sub(tr_far, "far") or tr_far
        pack_alimeeting_dir(sub / "audio_dir", sub / "textgrid_dir", args.shard_dir, "zh_alimeeting_far_train", "train", is_far=True)


if __name__ == "__main__":
    main()
