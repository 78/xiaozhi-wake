"""Pack .xzwk model (112-phoneme or Uni448 whole-syllable+EN) + hot-swappable keywords into assets.bin!"""
from __future__ import annotations
import argparse
import json
import struct
from pathlib import Path
from typing import List, Optional

from xz_g2p import text_to_phoneme_ids
from xz_uni448 import (
    text_to_uni448_ids, pinyin_en_to_uni448_ids, build_syl_dialect_alternates,
    UNI448_ID_TO_TOK, UNI448_EN_START,
)


def recommend_uni448_v2_threshold(tokens: List[int], is_tiny: bool = False,
                                  is_c3: Optional[bool] = None) -> tuple[float, Optional[str]]:
    """
    Calibrated per-keyword threshold for Uni448 Multi-Head (mode=2) from 5.23h bilingual streams
    (4.21h AliMeeting + 1.02h bilingual far-field speech) plus on-device validation
    with anti-partial-match gates (zh_floor=-7.0, zh3_floor=-4.5, en_floor=-6.5/-6.2,
    max_blank_gap=8, en_max_blank_gap=5, bias-invariant cross_head_alpha=0.30 small / 0.35 tiny):
      - ZH-4 / ZH-5+ target ~0.10 FA/h per keyword (zero near-field recall loss, 2.5x fewer video FAs).
      - ZH-3 / EN-Mid / EN-Long target ~0.25 FA/h per keyword.
    Returns (recommended_threshold, optional_warning).
    """
    if is_c3 is not None:
        is_tiny = bool(is_c3)
    n = len(tokens)
    has_zh = any(t < UNI448_EN_START for t in tokens)
    has_en = any(t >= UNI448_EN_START for t in tokens)
    if has_zh and has_en:
        if n <= 3:
            return (-2.05, "Mixed keyword <4 tokens is too short for reliable zero-shot")
        mix_warn = (
            "Mixed single-word keywords (e.g. 'Hi xiao zhi') can compete across heads with Mandarin words; "
            "prefer pure single-language keywords or separate ZH/EN entries"
        )
        if n == 4:
            return (-2.15 if is_tiny else -2.25, mix_warn)
        return (-2.55 if is_tiny else -2.65, mix_warn)
    if has_zh:
        if n <= 2:
            return (-1.40 if is_tiny else -1.10, "2-char Chinese wake word has high FA in zero-shot; use >=3 chars or finetune")
        if n == 3:
            return (-2.05 if is_tiny else -2.00, None)
        if n == 4:
            return (-2.85 if is_tiny else -2.80, None)
        return (-3.15, None)
    # Pure English phonemes (406..444) calibrated with bias-invariant cross_head_alpha + path-local dp_nb + prefix guards:
    #   small (499 KB): -2.55 / -2.65, alpha=0.30, en_floor=-6.5 -> 97.0% clean / 90.9% far, 0/35 AdvEN, 0 EN FA in 5.23h
    #   tiny  (160 KB): -2.60 / -2.75, alpha=0.35, en_floor=-6.2 -> 89.4% clean / 81.8% far (+21.2% far-field recall)
    if n <= 5:
        return (-1.95 if is_tiny else -1.90, "English keyword <6 phonemes is too short for zero-shot; use >=2 words (e.g. 'Hey Nova')")
    if n <= 7:
        return (-2.60 if is_tiny else -2.55, None)
    return (-2.75 if is_tiny else -2.65, None)


def pack_assets_bin(files: List[tuple[str, bytes]], out_path: str) -> bytes:
    """
    Pack files into xiaozhi-esp32 mmap_assets format:
      Each payload entry starts with 'ZZ' (2 bytes) + raw content (aligned to 16 bytes for SIMD mmap!).
      Header: stored_files (u32), checksum (u32, sum of bytes[12:] & 0xFFFF), stored_len (u32, len(bytes[12:])).
    """
    n = len(files)
    table_size = n * 44
    payload = bytearray()
    table = bytearray()

    for name, raw in files:
        cur_off = len(payload)
        abs_data_pos = 12 + table_size + cur_off + 2
        pad = (16 - (abs_data_pos % 16)) % 16
        if pad:
            payload.extend(b"\x00" * pad)
            cur_off = len(payload)
        assert (12 + table_size + cur_off + 2) % 16 == 0
        payload.extend(b"ZZ")
        payload.extend(raw)

        name_b = name.encode("utf-8")[:31]
        name_b = name_b + b"\x00" * (32 - len(name_b))
        table.extend(struct.pack("<32sIIHH", name_b, len(raw), cur_off, 0, 0))

    body = bytes(table) + bytes(payload)
    chksum = sum(body) & 0xFFFF
    hdr = struct.pack("<III", n, chksum, len(body))
    blob = hdr + body
    Path(out_path).write_bytes(blob)
    print(f"Packed {out_path}: {len(blob)/1024:.1f} KB ({n} files, chksum=0x{chksum:04x})")
    return blob


def unpack_assets_bin(blob: bytes) -> List[tuple[str, bytes]]:
    """Unpack an existing xiaozhi-esp32 mmap_assets .bin into [(filename, raw_bytes), ...]."""
    if len(blob) < 12:
        raise ValueError("Invalid base assets.bin (too short)")
    n, _, _ = struct.unpack_from("<III", blob, 0)
    table_size = n * 44
    files: List[tuple[str, bytes]] = []
    for i in range(n):
        raw_name, sz, off, _, _ = struct.unpack_from("<32sIIHH", blob, 12 + i * 44)
        name = raw_name.split(b"\x00", 1)[0].decode("utf-8")
        data_pos = 12 + table_size + off + 2  # skip 'ZZ' magic
        files.append((name, blob[data_pos:data_pos + sz]))
    return files


def detect_prefix_collisions(kw_list: List[dict]) -> List[tuple[str, str, str]]:
    """Detect enabled keyword pairs where a shorter word can hijack a longer word before completion.

    Returns a list of (short_text, long_text, kind) tuples where kind is:
      - "exact/fuzzy prefix": every position of the shorter word overlaps the longer word's token/alt set
      - "near-prefix": length >= 3, first token overlaps, and >= (len - 1) positions overlap
    """
    enabled = [kw for kw in kw_list if kw.get("enabled", True)]

    def _token_sets(kw: dict) -> List[set[int]]:
        toks = kw["tokens"]
        alts = kw.get("alt_tokens") or []
        sets: List[set[int]] = []
        for i, t in enumerate(toks):
            s = {int(t)}
            if i < len(alts) and alts[i]:
                s.update(int(a) for a in alts[i] if int(a) != 0)
            sets.append(s)
        return sets

    kw_sets = [(kw["text"], _token_sets(kw)) for kw in enabled]
    collisions: List[tuple[str, str, str]] = []
    for short_text, s_sets in kw_sets:
        n = len(s_sets)
        if n < 2:
            continue
        for long_text, l_sets in kw_sets:
            if len(l_sets) <= n:
                continue
            matches = sum(1 for i in range(n) if s_sets[i] & l_sets[i])
            if matches == n:
                collisions.append((short_text, long_text, "exact/fuzzy prefix"))
            elif n >= 3 and matches >= n - 1 and (s_sets[0] & l_sets[0]):
                collisions.append((short_text, long_text, "near-prefix"))
    return collisions


def _parse_kw_arg(raw_kw: str) -> tuple[str, Optional[str], Optional[float], float, bool]:
    """
    Parse keyword specification with optional explicit tokens, base threshold, sensitivity offset, and enabled flag:
      'Hey Nova'
      'Hey Nova:-2.55'
      'Hey Nova=HH EY N OW V AH:-2.55'
      'Hey Nova=HH EY N OW V AH:-2.55:+0.25'   (explicit base threshold + per-keyword sensitivity offset)
      'Hey Nova=HH EY N OW V AH::+0.30'        (auto base threshold + per-keyword sensitivity offset)
      'Hey Nova=HH EY N OW V AH:::off'         (packed disabled)
    Returns (text, spec_str, custom_thr, kw_sens_offset, enabled).
    """
    custom_thr: Optional[float] = None
    kw_sens_offset = 0.0
    enabled = True
    spec_str: Optional[str] = None

    # Split optional trailing :thr[:sens_offset[:on|off]] after text[=spec]
    parts = raw_kw.split(":")
    head = parts[0]
    if len(parts) >= 2 and parts[1].strip():
        custom_thr = float(parts[1].strip())
    if len(parts) >= 3 and parts[2].strip():
        kw_sens_offset = float(parts[2].strip())
    if len(parts) >= 4 and parts[3].strip():
        enabled = parts[3].strip().lower() not in ("0", "false", "off", "no")

    if "=" in head:
        kw, spec_str = head.split("=", 1)
    else:
        kw = head
    return kw.strip(), (spec_str.strip() if spec_str else None), custom_thr, kw_sens_offset, enabled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xzwk", required=True, help="Path to trained .xzwk file")
    ap.add_argument("--keywords", nargs="+", required=True,
                    help="Wake words ('text[=pinyin/ARPA][:thr[:sens_offset[:on|off]]]')")
    ap.add_argument("--threshold", type=float, default=None,
                    help="Global fallback threshold (omitting lets --dual-head auto-calibrate per keyword)")
    ap.add_argument("--sensitivity", choices=["strict", "balanced", "sensitive"], default="balanced",
                    help="Global sensitivity preset: strict (+0.35), balanced (0.0), sensitive (-0.20)")
    ap.add_argument("--sensitivity-offset", type=float, default=None,
                    help="Explicit global sensitivity offset (+stricter / -more sensitive; overrides --sensitivity)")
    ap.add_argument("--lang-mode", choices=["auto", "zh", "en", "bilingual"], default="auto",
                    help="Language head policy (auto skips unused head for pure-ZH or pure-EN!)")
    ap.add_argument("--min-pcm-peak", type=int, default=250,
                    help="1.0s sliding PCM peak energy floor (~-42 dBFS at 250; 0 disables night-silence gate)")
    ap.add_argument("--min-floor", type=float, default=None)
    ap.add_argument("--zh3-min-floor", type=float, default=-4.5,
                    help="Stricter weakest-token floor for 3-syllable ZH keywords (default: -4.5; -99 disables)")
    ap.add_argument("--en-min-floor", type=float, default=None,
                    help="EN head weakest-token log-prob floor (default: -6.5 S3 / -6.2 C3)")
    ap.add_argument("--cross-head-alpha", type=float, default=None,
                    help="Cross-head non-blank speech competition weight (default: 0.30 small / 0.35 tiny; 0 disables)")
    ap.add_argument("--en-prefix-min-avg", type=float, default=-4.0,
                    help="Min avg raw log-prob of first 2 phonemes for EN N>=6 (default: -4.0; -99 disables)")
    ap.add_argument("--en-prefix-min-tok", type=float, default=-5.0,
                    help="Min individual raw log-prob of first 2 phonemes for EN N>=6 (default: -5.0; -99 disables)")
    ap.add_argument("--fuzzy-penalty", type=float, default=None)
    ap.add_argument("--blank-penalty", type=float, default=0.05)
    ap.add_argument("--filler-beta", type=float, default=0.0)
    ap.add_argument("--len-bias", type=float, default=-1.5)
    ap.add_argument("--max-blank-gap", type=int, default=None)
    ap.add_argument("--en-max-blank-gap", type=int, default=5)
    ap.add_argument("--min-nb", type=int, default=2)
    ap.add_argument("--en-min-nb", type=int, default=3)
    ap.add_argument("--zh-nb-blk-lp", type=float, default=-0.10)
    ap.add_argument("--en-nb-blk-lp", type=float, default=-0.35)
    ap.add_argument("--cooldown-frames", type=int, default=35)
    ap.add_argument("--prefix-defer-frames", type=int, default=0,
                    help="Opt-in deferral window in 40ms frames when a shorter keyword collides with a longer one (default: 0; try 4-6 for multi-command sets)")
    ap.add_argument("--no-fuzzy", action="store_true")
    ap.add_argument("--no-mixed-dual-gate", action="store_true",
                    help="Disable requiring both ZH & EN activity on mixed keywords (not recommended)")
    ap.add_argument("--dual-head", "--multi-head", dest="dual_head", action="store_true",
                    help="Use Uni448 v2 Decoupled Multi-Head decoder (mode=2: [0..405] ZH + [445,406..444] EN)")
    ap.add_argument("--merge-base-assets", type=str, default=None,
                    help="Merge xiaozhi_wake.xzwk + index.json['xiaozhi_wake'] into an existing UI generated_assets.bin")
    ap.add_argument("--test-mode", action="store_true",
                    help="Keep wake-word engine continuously active without entering dialogue")
    ap.add_argument("--out", required=True, help="Output assets.bin path")
    args = ap.parse_args()

    xzwk_bytes = Path(args.xzwk).read_bytes()
    model_ch = struct.unpack_from("<H", xzwk_bytes, 14)[0]
    vocab_size = struct.unpack_from("<H", xzwk_bytes, 22)[0]
    is_uni448 = vocab_size > 112
    is_tiny_model = model_ch < 96
    tier_name = "tiny" if is_tiny_model else "small"

    sens_map = {"strict": 0.35, "balanced": 0.0, "sensitive": -0.20}
    sens_offset = args.sensitivity_offset if args.sensitivity_offset is not None else sens_map[args.sensitivity]

    threshold = args.threshold if args.threshold is not None else (-2.80 if (is_uni448 and not is_tiny_model) else (-2.85 if is_uni448 else -2.00))
    min_floor = args.min_floor if args.min_floor is not None else (-7.0 if is_uni448 else -8.0)
    en_min_floor = args.en_min_floor if args.en_min_floor is not None else (-6.2 if is_tiny_model else -6.5)
    cross_head_alpha = args.cross_head_alpha if args.cross_head_alpha is not None else ((0.35 if is_tiny_model else 0.30) if args.dual_head else 0.0)
    fuzzy_pen = args.fuzzy_penalty if args.fuzzy_penalty is not None else (-1.20 if is_uni448 else -0.60)
    max_gap = args.max_blank_gap if args.max_blank_gap is not None else 8
    decode_mode = (2 if args.dual_head else 1) if is_uni448 else 0
    mode_label = "Uni448 Multi-Head" if decode_mode == 2 else ("Uni448 v1 NLL-Gated" if decode_mode == 1 else "Legacy 112 Peak-Stay")
    print(f"Detected .xzwk vocab_size={vocab_size}, ch={model_ch} (tier={tier_name}, {mode_label})")
    print(f"Config: lang_mode={args.lang_mode}, sensitivity={args.sensitivity} (offset={sens_offset:+.2f}), min_pcm_peak={args.min_pcm_peak}, cross_head_alpha={cross_head_alpha:.2f}, en_floor={en_min_floor:.1f}, mixed_dual_gate={not args.no_mixed_dual_gate}")

    kw_list = []
    for raw_kw in args.keywords:
        kw, spec_str, custom_thr, kw_sens_off, enabled = _parse_kw_arg(raw_kw)
        if is_uni448:
            toks = pinyin_en_to_uni448_ids(spec_str) if spec_str else text_to_uni448_ids(kw)
            item = {"text": kw, "tokens": toks}
            if not args.no_fuzzy:
                alts = [build_syl_dialect_alternates(t) for t in toks]
                if any(alts):
                    item["alt_tokens"] = alts
            tok_names = [UNI448_ID_TO_TOK[t] for t in toks]
            if custom_thr is None and decode_mode == 2 and args.threshold is None:
                custom_thr, warn = recommend_uni448_v2_threshold(toks, is_tiny=is_tiny_model)
                if warn:
                    print(f"  [WARN] '{kw}': {warn}")
        else:
            toks = text_to_phoneme_ids(kw)
            item = {"text": kw, "tokens": toks}
            tok_names = toks

        if len(toks) == 0:
            raise ValueError(f"Keyword '{kw}' produced 0 tokens")
        if decode_mode == 2 and len(toks) == 1 and args.min_nb > 1:
            raise ValueError(
                f"Single-token keyword '{kw}' cannot trigger in Multi-Head mode with min_nb={args.min_nb} (> 1); "
                "use a multi-token keyword or pass --min-nb 1 explicitly."
            )

        if custom_thr is not None:
            item["threshold"] = custom_thr
        if abs(kw_sens_off) > 1e-6:
            item["sensitivity_offset"] = kw_sens_off
        if not enabled:
            item["enabled"] = False
        eff_t = (custom_thr if custom_thr is not None else threshold) + sens_offset + kw_sens_off
        print(f"  Keyword '{kw}' (base={custom_thr if custom_thr is not None else threshold:.2f}, off={kw_sens_off:+.2f}, eff={eff_t:.2f}, en={enabled}) -> {len(toks)} tokens: {tok_names}")
        kw_list.append(item)

    if args.prefix_defer_frames < 0:
        raise ValueError("--prefix-defer-frames must be >= 0")
    collisions = detect_prefix_collisions(kw_list)
    for short_t, long_t, kind in collisions:
        advice = (
            "consider renaming or passing --prefix-defer-frames 6"
            if args.prefix_defer_frames == 0
            else f"mitigated by --prefix-defer-frames {args.prefix_defer_frames}"
        )
        print(f"  [WARN] Prefix collision ({kind}): '{short_t}' may hijack '{long_t}' ({advice})")

    xiaozhi_wake_obj = {
        "model": "xiaozhi_wake.xzwk",
        "decode_mode": decode_mode,
        "language_mode": args.lang_mode,
        "threshold": threshold,
        "sensitivity": args.sensitivity,
        "sensitivity_offset": sens_offset,
        "min_pcm_peak": args.min_pcm_peak,
        "min_token_floor": min_floor,
        "zh3_min_token_floor": args.zh3_min_floor,
        "en_min_token_floor": en_min_floor,
        "cross_head_alpha": cross_head_alpha,
        "en_prefix_min_avg": args.en_prefix_min_avg,
        "en_prefix_min_tok": args.en_prefix_min_tok,
        "fuzzy_penalty": fuzzy_pen,
        "blank_penalty": args.blank_penalty,
        "filler_beta": args.filler_beta,
        "len_bias": args.len_bias,
        "max_blank_gap": max_gap,
        "en_max_blank_gap": args.en_max_blank_gap,
        "min_nb": args.min_nb,
        "en_min_nb": args.en_min_nb,
        "zh_nb_blk_lp": args.zh_nb_blk_lp,
        "en_nb_blk_lp": args.en_nb_blk_lp,
        "cooldown_frames": args.cooldown_frames,
        "prefix_defer_frames": args.prefix_defer_frames,
        "enable_fuzzy": not args.no_fuzzy,
        "mixed_require_both_heads": not args.no_mixed_dual_gate,
        "test_mode": bool(args.test_mode),
        "keywords": kw_list,
    }

    if args.merge_base_assets:
        base_files = unpack_assets_bin(Path(args.merge_base_assets).read_bytes())
        merged: List[tuple[str, bytes]] = []
        base_index: dict = {"version": 1}
        for fname, fdata in base_files:
            if fname == "index.json":
                base_index = json.loads(fdata.decode("utf-8"))
            elif fname in ("xiaozhi_wake.xzwk", "xz_kws.xzwk"):
                continue
            else:
                merged.append((fname, fdata))
        base_index.pop("xz_kws", None)
        base_index["xiaozhi_wake"] = xiaozhi_wake_obj
        idx_bytes = json.dumps(base_index, ensure_ascii=False, indent=2).encode("utf-8")
        out_files = [("index.json", idx_bytes), ("xiaozhi_wake.xzwk", xzwk_bytes)] + merged
        print(f"Merging xiaozhi_wake into base UI assets ({len(merged)} preserved UI/font/emoji files)")
        pack_assets_bin(out_files, args.out)
    else:
        index_json = {"version": 1, "xiaozhi_wake": xiaozhi_wake_obj}
        idx_bytes = json.dumps(index_json, ensure_ascii=False, indent=2).encode("utf-8")
        pack_assets_bin([("index.json", idx_bytes), ("xiaozhi_wake.xzwk", xzwk_bytes)], args.out)


if __name__ == "__main__":
    main()
