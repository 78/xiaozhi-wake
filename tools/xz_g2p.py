"""Unified Chinese + English Phoneme G2P matching xz_kws_vocab.h (112 tokens)."""
from __future__ import annotations
import re
from typing import List, Tuple

VOCAB_SIZE = 112
BLANK_ID = 0

ZH_INITIALS = [
    "b", "p", "m", "f",
    "d", "t", "n", "l",
    "g", "k", "h",
    "j", "q", "x",
    "zh", "ch", "sh", "r",
    "z", "c", "s",
    "y", "w",
]  # IDs 1..23

ZH_FINALS = [
    "a", "o", "e", "i", "u", "v",
    "ii", "iii",  # zi/ci/si vs zhi/chi/shi/ri apical vowels
    "ai", "ei", "ui", "ao", "ou", "iu",
    "ie", "ve", "er",
    "an", "en", "in", "un", "vn",
    "ang", "eng", "ing", "ong",
    "ia", "iao", "ian", "iang", "iong",
    "ua", "uo", "uai", "uan", "uang",
    "ueng", "van", "io", "ee", "ng",
]  # IDs 24..64

EN_PHONES = [
    "AA", "AE", "AH", "AO", "AW", "AY",
    "B", "CH", "D", "DH", "EH", "ER",
    "EY", "F", "G", "HH", "IH", "IY",
    "JH", "K", "L", "M", "N", "NG",
    "OW", "OY", "P", "R", "S", "SH",
    "T", "TH", "UH", "UW", "V", "W",
    "Y", "Z", "ZH",
]  # IDs 65..103

ID_TO_TOKEN: List[str] = ["<blank>"] + [f"zh_{x}" for x in ZH_INITIALS] + [f"zh_{x}" for x in ZH_FINALS] + [f"en_{x}" for x in EN_PHONES]
assert len(ID_TO_TOKEN) == 104
TOKEN_TO_ID = {tok: i for i, tok in enumerate(ID_TO_TOKEN)}

_ZH_INIT_SET = set(ZH_INITIALS)
_ZH_FINAL_SET = set(ZH_FINALS)
_EN_SET = set(EN_PHONES)

# Lazy singletons
_G2P_EN = None
_CMU_DICT = None


def _split_pinyin_syllable(syl: str) -> List[int]:
    """Split a tone-stripped pinyin syllable (e.g. 'xiao', 'zhi', 'nv', 'yuan') into 1 or 2 token IDs."""
    s = syl.lower().strip()
    s = re.sub(r"[0-9]", "", s).replace("ü", "v").replace("u:", "v")
    if not s or not s.isalpha():
        return []

    # Direct single-syllable specials
    if s in ("er", "ng", "hm", "hng"):
        return [TOKEN_TO_ID["zh_er" if s == "er" else "zh_ng"]]

    # Match initial (2-char first: zh/ch/sh)
    init = ""
    if len(s) >= 2 and s[:2] in ("zh", "ch", "sh"):
        init = s[:2]
        fin = s[2:]
    elif s[0] in _ZH_INIT_SET:
        init = s[0]
        fin = s[1:]
    else:
        fin = s

    # Standardize pinyin orthographic rules -> true phonetic finals
    if init in ("z", "c", "s") and fin == "i":
        fin = "ii"
    elif init in ("zh", "ch", "sh", "r") and fin == "i":
        fin = "iii"
    elif init in ("j", "q", "x", "y"):
        if fin == "u":
            fin = "v"
        elif fin == "ue":
            fin = "ve"
        elif fin == "uan":
            fin = "van"
        elif fin == "un":
            fin = "vn"
    if fin == "ue":
        fin = "ve"
    elif fin == "iou":
        fin = "iu"
    elif fin == "uei":
        fin = "ui"
    elif fin == "uen":
        fin = "un"
    elif fin == "ê":
        fin = "ee"
    # Standalone y/w orthographic normalization
    if init == "y" and fin == "i":
        # yi -> y + i (keep initial y + i for clean alignment)
        pass
    elif init == "w" and fin == "u":
        pass

    ids: List[int] = []
    if init:
        tid = TOKEN_TO_ID.get(f"zh_{init}")
        if tid is not None:
            ids.append(tid)
    if fin:
        tid = TOKEN_TO_ID.get(f"zh_{fin}")
        if tid is not None:
            ids.append(tid)
        else:
            # Rare fallback (e.g. 'yo' -> 'io')
            if fin == "o" and init == "y":
                ids.append(TOKEN_TO_ID["zh_io"])
            elif fin in ("n", "m"):
                ids.append(TOKEN_TO_ID["zh_ng"])
    return ids


def _load_cmudict():
    global _CMU_DICT
    if _CMU_DICT is None:
        try:
            import cmudict
        except ModuleNotFoundError as exc:
            raise ImportError(
                "Missing 'cmudict' for automatic English G2P. "
                "Install it (`pip install cmudict`) or pass explicit ARPAbet tokens, "
                "e.g. 'Hey Nova=HH EY N OW V AH'."
            ) from exc
        raw = cmudict.dict()
        _CMU_DICT = {k.lower(): [re.sub(r"[0-9]", "", p).upper() for p in v[0]] for k, v in raw.items() if v}
    return _CMU_DICT


# Lightweight deterministic offline letter-to-phoneme fallback for OOV English names (e.g. 'Nabu', 'Xiaozhi')
_OOV_RULES = [
    ("tion", ["SH", "AH", "N"]), ("ch", ["CH"]), ("sh", ["SH"]), ("th", ["TH"]),
    ("ph", ["F"]), ("ng", ["NG"]), ("qu", ["K", "W"]), ("ck", ["K"]),
    ("ee", ["IY"]), ("oo", ["UW"]), ("ai", ["EY"]), ("ay", ["EY"]),
    ("ea", ["IY"]), ("oa", ["OW"]), ("ou", ["AW"]), ("ow", ["OW"]),
    ("oi", ["OY"]), ("oy", ["OY"]), ("ar", ["AA", "R"]), ("er", ["ER"]),
    ("ir", ["ER"]), ("or", ["AO", "R"]), ("ur", ["ER"]),
    ("a", ["AE"]), ("b", ["B"]), ("c", ["K"]), ("d", ["D"]), ("e", ["EH"]),
    ("f", ["F"]), ("g", ["G"]), ("h", ["HH"]), ("i", ["IH"]), ("j", ["JH"]),
    ("k", ["K"]), ("l", ["L"]), ("m", ["M"]), ("n", ["N"]), ("o", ["OW"]),
    ("p", ["P"]), ("q", ["K"]), ("r", ["R"]), ("s", ["S"]), ("t", ["T"]),
    ("u", ["AH"]), ("v", ["V"]), ("w", ["W"]), ("x", ["K", "S"]),
    ("y", ["Y"]), ("z", ["Z"]),
]


def _oov_en_g2p(word: str) -> List[str]:
    w = re.sub(r"[^a-z]", "", word.lower())
    out: List[str] = []
    i = 0
    while i < len(w):
        matched = False
        for pat, phs in _OOV_RULES:
            if w.startswith(pat, i):
                out.extend(phs)
                i += len(pat)
                matched = True
                break
        if not matched:
            i += 1
    return out


def _en_word_to_ids(word: str) -> List[int]:
    d = _load_cmudict()
    ids: List[int] = []
    for sub in re.findall(r"[A-Za-z']+", word.lower()):
        phones = d.get(sub) or d.get(sub.replace("'", "")) or _oov_en_g2p(sub)
        for p in phones:
            if p in _EN_SET:
                ids.append(TOKEN_TO_ID[f"en_{p}"])
    return ids


def text_to_phoneme_ids(text: str, lang_hint: str = "auto") -> List[int]:
    """Convert Chinese, English, or mixed text to unified token IDs (1..103)."""
    from pypinyin import lazy_pinyin, Style

    text = text.strip()
    if not text:
        return []

    if lang_hint == "en":
        return _en_word_to_ids(text)

    # Segment into contiguous CJK runs vs Latin word runs
    ids: List[int] = []
    tokens = re.findall(r"[\u4e00-\u9fff]+|[A-Za-z][A-Za-z']*|[0-9]+", text)
    for seg in tokens:
        if "\u4e00" <= seg[0] <= "\u9fff":
            syls = lazy_pinyin(seg, style=Style.NORMAL, errors="ignore")
            for syl in syls:
                ids.extend(_split_pinyin_syllable(syl))
        elif seg[0].isalpha():
            if lang_hint == "pinyin":
                ids.extend(_split_pinyin_syllable(seg))
            else:
                ids.extend(_en_word_to_ids(seg))
    return ids


def pinyin_list_to_ids(pinyin_str: str) -> List[int]:
    """Convert space-separated pinyin string (e.g. 'ni hao xiao zhi') to token IDs."""
    ids: List[int] = []
    for syl in pinyin_str.strip().split():
        ids.extend(_split_pinyin_syllable(syl))
    return ids


def ids_to_tokens(ids: List[int]) -> List[str]:
    return [ID_TO_TOKEN[i] if 0 <= i < len(ID_TO_TOKEN) else f"?{i}" for i in ids]


if __name__ == "__main__":
    for s in ["你好小智", "小爱同学", "你好大白", "Hey Nova", "Hi 小智", "OK Jarvis"]:
        ids = text_to_phoneme_ids(s)
        print(f"{s:12s} -> ({len(ids):2d}) {ids_to_tokens(ids)}")
