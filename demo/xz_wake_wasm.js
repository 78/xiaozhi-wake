/*
 * xiaozhi-wake — Zero-Dependency Browser & Node.js WebAssembly Wrapper + Offline G2P
 * Copyright (c) 2026 Terrence (https://github.com/78/xiaozhi-wake)
 * SPDX-License-Identifier: MIT
 */
(function (root) {
  "use strict";

  const DATA = root.XZ_WAKE_DATA || {};
  const ZH_SYLS = DATA.zhSyllables || [];
  const EN_PHONES = DATA.enPhones || [];
  const EN_START = DATA.enStart || 406;
  const DIALECT_ALTS = DATA.dialectAlts || {};
  const EN_DICT = DATA.enDict || {};

  const SYL_TO_ID = Object.create(null);
  const ID_TO_TOK = new Array(448).fill("<pad>");
  ID_TO_TOK[0] = "<zh_blk>";
  ID_TO_TOK[445] = "<en_blk>";
  for (let i = 0; i < ZH_SYLS.length; i++) {
    SYL_TO_ID[ZH_SYLS[i]] = i + 1;
    ID_TO_TOK[i + 1] = ZH_SYLS[i];
  }
  const EN_TO_ID = Object.create(null);
  for (let i = 0; i < EN_PHONES.length; i++) {
    EN_TO_ID[EN_PHONES[i]] = EN_START + i;
    ID_TO_TOK[EN_START + i] = "en_" + EN_PHONES[i];
  }

  // Build reverse Hanzi -> pinyin map once
  const HANZI_TO_PY = Object.create(null);
  if (DATA.pyChars) {
    for (const [py, chars] of Object.entries(DATA.pyChars)) {
      for (const ch of chars) {
        if (!HANZI_TO_PY[ch]) HANZI_TO_PY[ch] = py;
      }
    }
  }

  // Lightweight rule-based English G2P fallback for unseen English words
  function fallbackEnglishWordToPhones(word) {
    const w = word.toLowerCase().replace(/[^a-z]/g, "");
    if (!w) return [];
    const rules = [
      ["tion", ["SH", "AH", "N"]],
      ["sion", ["ZH", "AH", "N"]],
      ["igh", ["AY"]],
      ["tch", ["CH"]],
      ["sch", ["S", "K"]],
      ["sh", ["SH"]],
      ["ch", ["CH"]],
      ["th", ["TH"]],
      ["ph", ["F"]],
      ["wh", ["W"]],
      ["ng", ["NG"]],
      ["ck", ["K"]],
      ["qu", ["K", "W"]],
      ["ee", ["IY"]],
      ["ea", ["IY"]],
      ["oo", ["UW"]],
      ["ou", ["AW"]],
      ["ow", ["OW"]],
      ["ai", ["EY"]],
      ["ay", ["EY"]],
      ["ey", ["EY"]],
      ["oi", ["OY"]],
      ["oy", ["OY"]],
      ["ar", ["AA", "R"]],
      ["er", ["ER"]],
      ["ir", ["ER"]],
      ["ur", ["ER"]],
      ["or", ["AO", "R"]],
      ["al", ["AO", "L"]],
      ["kn", ["N"]],
      ["wr", ["R"]],
    ];
    const single = {
      a: ["AE"], b: ["B"], c: ["K"], d: ["D"], e: ["EH"], f: ["F"], g: ["G"],
      h: ["HH"], i: ["IH"], j: ["JH"], k: ["K"], l: ["L"], m: ["M"], n: ["N"],
      o: ["OW"], p: ["P"], q: ["K"], r: ["R"], s: ["S"], t: ["T"], u: ["AH"],
      v: ["V"], w: ["W"], x: ["K", "S"], y: ["Y"], z: ["Z"],
    };
    const out = [];
    let i = 0;
    while (i < w.length) {
      if (i === w.length - 1 && w[i] === "e" && w.length > 2) {
        break; // silent trailing 'e'
      }
      if (i > 0 && w[i] === w[i - 1] && !"aeiou".includes(w[i])) {
        i++;
        continue;
      }
      let matched = false;
      for (const [pat, phs] of rules) {
        if (w.startsWith(pat, i)) {
          out.push(...phs);
          i += pat.length;
          matched = true;
          break;
        }
      }
      if (!matched) {
        const ch = w[i];
        if (ch === "c" && i + 1 < w.length && "eiy".includes(w[i + 1])) {
          out.push("S");
        } else if (ch === "y" && i === w.length - 1) {
          out.push("IY");
        } else if (single[ch]) {
          out.push(...single[ch]);
        }
        i++;
      }
    }
    return out;
  }

  function normalizePinyin(s) {
    let p = s.toLowerCase().replace(/ü/g, "v").replace(/[^a-z]/g, "");
    if (p === "lue") p = "lve";
    else if (p === "nue") p = "nve";
    return p;
  }

  /**
   * Parse a user wake-word string into UNI448 token IDs.
   * Supports:
   *   - "Hey Nova" / "Hi Alexa" (English words via CMUdict + rule fallback)
   *   - "HH EY N OW V AH" (explicit uppercase ARPAbet phonemes)
   *   - "ni hao xiao zhi" (toneless Mandarin pinyin)
   *   - Mandarin Hanzi characters (via embedded offline G2P table)
   *   - "Label=spec" (explicit override, e.g. "Hey Jarvis=HH EY JH AA R V IH S")
   */
  function tokenizeWakeWord(rawInput) {
    let label = rawInput.trim();
    let spec = label;
    const eqIdx = label.indexOf("=");
    if (eqIdx > 0) {
      spec = label.slice(eqIdx + 1).trim();
      label = label.slice(0, eqIdx).trim();
    }
    const tokens = [];
    const unknown = [];
    const parts = spec.match(/[\u4e00-\u9fff]+|[A-Za-z]+/g) || [];
    for (const part of parts) {
      if (/^[\u4e00-\u9fff]+$/.test(part)) {
        for (const ch of part) {
          const py = HANZI_TO_PY[ch];
          if (py && SYL_TO_ID[py]) {
            tokens.push(SYL_TO_ID[py]);
          } else {
            unknown.push(ch);
          }
        }
      } else {
        // Explicit uppercase ARPAbet phoneme? (e.g. HH, AY, JH, AA, N, R)
        const stripped = part.replace(/\d+$/, "");
        if (part === part.toUpperCase() && EN_TO_ID[stripped]) {
          tokens.push(EN_TO_ID[stripped]);
          continue;
        }
        // Check if entire space-separated spec is lowercase Chinese pinyin
        const lower = part.toLowerCase();
        const normPy = normalizePinyin(lower);
        const allLowerAscii = parts.every((x) => /^[a-z]+$/.test(x) && SYL_TO_ID[normalizePinyin(x)]);
        if (allLowerAscii && SYL_TO_ID[normPy]) {
          tokens.push(SYL_TO_ID[normPy]);
          continue;
        }
        // Otherwise English word lookup -> fallback
        const dictEntry = EN_DICT[lower];
        const phs = dictEntry ? dictEntry.split(" ") : fallbackEnglishWordToPhones(lower);
        if (phs.length) {
          for (const ph of phs) {
            if (EN_TO_ID[ph]) tokens.push(EN_TO_ID[ph]);
          }
        } else {
          unknown.push(part);
        }
      }
    }

    const tokenNames = tokens.map((id) => ID_TO_TOK[id] || String(id));
    const alts = tokens.map((id) => DIALECT_ALTS[String(id)] || []);
    return { label, spec, tokens, tokenNames, alts, unknown };
  }

  /**
   * Exact mirror of tools/pack_xz_assets.py::recommend_uni448_v2_threshold()
   */
  function recommendThreshold(tokens, isTiny) {
    const n = tokens.length;
    const hasZh = tokens.some((t) => t < EN_START);
    const hasEn = tokens.some((t) => t >= EN_START);
    if (hasZh && hasEn) {
      if (n <= 3) return { threshold: -2.05, warning: "Mixed-language keywords under 4 tokens have high false alarms; prefer pure single-language keywords." };
      const w = "Avoid single mixed-language keywords; use pure single-language keywords or register separate English and Mandarin entries.";
      return { threshold: n === 4 ? (isTiny ? -2.15 : -2.25) : (isTiny ? -2.55 : -2.65), warning: w };
    }
    if (hasZh) {
      if (n <= 2) return { threshold: isTiny ? -1.40 : -1.10, warning: "2-syllable Mandarin keywords have high false alarms in zero-shot mode; use >=3 syllables (4 is optimal)." };
      if (n === 3) return { threshold: isTiny ? -2.05 : -2.00, warning: null };
      if (n === 4) return { threshold: isTiny ? -2.85 : -2.80, warning: null };
      return { threshold: -3.15, warning: null };
    }
    if (n <= 5) {
      return { threshold: isTiny ? -1.95 : -1.90, warning: "English keywords under 6 phonemes are too short; use at least 2 words (e.g. 'Hey Nova' or 'Hi Alexa')." };
    }
    if (n <= 7) return { threshold: isTiny ? -2.60 : -2.55, warning: null };
    return { threshold: isTiny ? -2.75 : -2.65, warning: null };
  }

  class XzWakeWasmEngine {
    constructor(instance) {
      this.instance = instance;
      this.exports = instance.exports;
      this.memory = instance.exports.memory;
      this.keywords = [];
      this.modelInfo = null;
    }

    static async load(wasmUrlOrBytes) {
      const imports = {
        env: {
          expf: (x) => Math.fround(Math.exp(x)),
          logf: (x) => Math.fround(Math.log(x)),
        },
      };
      let bytes;
      if (wasmUrlOrBytes instanceof Uint8Array || wasmUrlOrBytes instanceof ArrayBuffer) {
        bytes = wasmUrlOrBytes instanceof ArrayBuffer ? new Uint8Array(wasmUrlOrBytes) : wasmUrlOrBytes;
      } else {
        const resp = await fetch(wasmUrlOrBytes);
        if (!resp.ok) throw new Error(`Failed to fetch WASM (${resp.status}): ${wasmUrlOrBytes}`);
        bytes = new Uint8Array(await resp.arrayBuffer());
      }
      const { instance } = await WebAssembly.instantiate(bytes, imports);
      return new XzWakeWasmEngine(instance);
    }

    initModel(modelBytes, opts = {}) {
      const e = this.exports;
      e.wasm_heap_reset();
      const ptr = e.wasm_alloc(modelBytes.byteLength);
      if (!ptr) throw new Error("WASM heap allocation failed for model");
      new Uint8Array(this.memory.buffer, ptr, modelBytes.byteLength).set(modelBytes);

      const minPeak = opts.minPcmPeak !== undefined ? opts.minPcmPeak : 500;
      const sensOff = opts.sensitivityOffset !== undefined ? opts.sensitivityOffset : 0.0;
      const crossAlpha = opts.crossHeadAlpha !== undefined ? opts.crossHeadAlpha : -1.0;

      const rc = e.wasm_init(ptr, modelBytes.byteLength, minPeak, sensOff, crossAlpha);
      if (rc !== 0) throw new Error(`xz_wake_init failed (code ${rc})`);

      const isTiny = e.wasm_model_is_tiny() !== 0;
      this.modelInfo = {
        sizeBytes: modelBytes.byteLength,
        vocab: e.wasm_model_vocab(),
        ch: e.wasm_model_ch(),
        hidden: e.wasm_model_hidden(),
        blocks: e.wasm_model_blocks(),
        arenaBytes: e.wasm_model_arena_bytes(),
        isTiny,
        tier: isTiny ? "tiny" : "small",
        defaultCrossAlpha: isTiny ? 0.35 : 0.30,
      };
      this.keywords = [];
      return this.modelInfo;
    }

    setKeywords(kwSpecs, enableFuzzy = true) {
      const e = this.exports;
      e.wasm_clear_keywords();
      this.keywords = [];
      const MAX_ALT = 6;
      const enc = new TextEncoder();

      for (let idx = 0; idx < kwSpecs.length && idx < 8; idx++) {
        const k = kwSpecs[idx];
        const toks = k.tokens;
        if (!toks || !toks.length || toks.length > 16) continue;

        // Write label
        const lblPtr = e.wasm_lbl_buf_ptr();
        const lblMem = new Uint8Array(this.memory.buffer, lblPtr, 64);
        lblMem.fill(0);
        const encLbl = enc.encode(k.label || `kw_${idx}`).subarray(0, 47);
        lblMem.set(encLbl);

        // Write tokens
        const tokPtr = e.wasm_tok_buf_ptr();
        const tokMem = new Uint16Array(this.memory.buffer, tokPtr, 16);
        for (let i = 0; i < toks.length; i++) tokMem[i] = toks[i];

        // Write dialect alternates
        const altPtr = e.wasm_alt_buf_ptr();
        const altMem = new Uint16Array(this.memory.buffer, altPtr, 16 * MAX_ALT);
        const cntPtr = e.wasm_alt_cnt_ptr();
        const cntMem = new Uint8Array(this.memory.buffer, cntPtr, 16);
        altMem.fill(0);
        cntMem.fill(0);
        let hasAnyAlt = false;
        if (enableFuzzy && k.alts) {
          for (let i = 0; i < toks.length; i++) {
            const row = k.alts[i] || [];
            const c = Math.min(row.length, MAX_ALT);
            cntMem[i] = c;
            for (let a = 0; a < c; a++) {
              altMem[i * MAX_ALT + a] = row[a];
              hasAnyAlt = true;
            }
          }
        }

        const rc = e.wasm_add_keyword(idx, toks.length, hasAnyAlt ? 1 : 0, k.threshold);
        if (rc >= 0) {
          if (k.enabled === false) e.wasm_set_keyword_enabled(idx, 0);
          this.keywords.push({ ...k, id: idx });
        }
      }
    }

    reset() { this.exports.wasm_reset(); }
    setSensitivityOffset(v) { this.exports.wasm_set_sensitivity_offset(v); }
    setCrossHeadAlpha(v) { this.exports.wasm_set_cross_head_alpha(v); }
    setMinPcmPeak(v) { this.exports.wasm_set_min_pcm_peak(v | 0); }
    setLanguageMode(m) { this.exports.wasm_set_language_mode(m | 0); }
    setKeywordEnabled(id, en) { this.exports.wasm_set_keyword_enabled(id, en ? 1 : 0); }
    setKeywordThreshold(id, thr) { this.exports.wasm_set_keyword_threshold(id, thr); }

    feed(int16Pcm) {
      const e = this.exports;
      const cap = e.wasm_pcm_buf_cap();
      const ptr = e.wasm_pcm_buf_ptr();
      const buf = new Int16Array(this.memory.buffer, ptr, cap);
      let triggered = null;
      let totalSteps = 0;
      let lastPeak = 0;
      let suppressedQuiet = false;

      for (let off = 0; off < int16Pcm.length; off += cap) {
        const len = Math.min(cap, int16Pcm.length - off);
        buf.set(int16Pcm.subarray(off, off + len));
        const rc = e.wasm_feed(len);
        totalSteps += e.wasm_res_steps_run();
        lastPeak = e.wasm_res_pcm_peak();
        if (e.wasm_res_suppressed_quiet()) suppressedQuiet = true;
        if (rc > 0) {
          const kwId = e.wasm_res_keyword_id();
          const kw = this.keywords.find((x) => x.id === kwId);
          triggered = {
            keywordId: kwId,
            label: kw ? kw.label : `kw_${kwId}`,
            score: e.wasm_res_score(),
            pcmPeak: e.wasm_res_pcm_peak(),
            durFrames: e.wasm_res_dur_frames(),
            activeNb: e.wasm_res_active_nb(),
            worstTokenLp: e.wasm_res_worst_token_lp(),
            sampleOffset: off + len,
          };
        }
      }
      return { triggered, stepsRun: totalSteps, pcmPeak: lastPeak, suppressedQuiet };
    }
  }

  root.XzWake = {
    XzWakeWasmEngine,
    tokenizeWakeWord,
    recommendThreshold,
    ID_TO_TOK,
    SYL_TO_ID,
    EN_TO_ID,
  };
})(typeof window !== "undefined" ? window : globalThis);
