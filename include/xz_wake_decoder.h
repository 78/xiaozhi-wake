/*
 * xiaozhi-wake — Generalized Decoupled Multi-Head CTC-DP Wake-Word Decoder
 * Copyright (c) 2026 Terrence (https://github.com/78/xiaozhi-wake)
 * SPDX-License-Identifier: MIT
 */

#ifndef XZ_WAKE_DECODER_H_
#define XZ_WAKE_DECODER_H_

#include <stddef.h>
#include <stdint.h>
#include "xz_wake_format.h"

#ifdef __cplusplus
extern "C" {
#endif

#define XZ_WAKE_MAX_KEYWORDS 8
#define XZ_WAKE_MAX_KW_TOKENS 16
#define XZ_WAKE_MAX_ALT_TOKENS 6
#define XZ_WAKE_FILLER_HIST_LEN 64 /* 64 * 40ms = 2.56s rolling LLR prefix sum */

#define XZ_WAKE_DECODE_PEAK_STAY 0  /* Legacy 112-phoneme Peak-Stay CTC decoder */
#define XZ_WAKE_DECODE_NLL_GATED 1  /* Joint-vocab NLL-Gated CTC decoder (Uni448 v1) */
#define XZ_WAKE_DECODE_MULTI_HEAD 2 /* Decoupled Multi-Head CTC decoder (1..8 heads) */

/* Convenience language-mode aliases mapped onto active_head_mask for Uni448 (head 0=zh, 1=en) */
#define XZ_WAKE_LANG_AUTO 0
#define XZ_WAKE_LANG_ZH_ONLY 1
#define XZ_WAKE_LANG_EN_ONLY 2
#define XZ_WAKE_LANG_BILINGUAL 3

typedef struct {
    int decode_mode;           /* 0=Peak-Stay, 1=NLL-Gated, 2=Multi-Head (default) */
    uint8_t active_head_mask;  /* 0 = auto (infer from enabled keywords), else bitmask of heads */
    float threshold;           /* Global fallback trigger threshold (higher = stricter) */
    float sensitivity_offset;  /* Global offset added to every keyword threshold (+stricter/-looser)
                                */
    float min_token_floor;     /* Default/ZH weakest-token peak log-prob floor (default -7.0) */
    float zh3_min_token_floor; /* Stricter floor for 3-syllable words (default -4.5; <=-90 off) */
    float en_min_token_floor;  /* Default EN head weakest-token floor (default -6.5) */
    float filler_beta;         /* Optional LLR background subtraction weight (default 0.0) */
    float fuzzy_penalty;       /* Log-prob penalty for dialect fuzzy alternates (default -1.2) */
    float len_bias;            /* Legacy Peak-Stay length bias (default -1.5) */
    float blank_penalty;       /* Inter-token blank step penalty (default 0.05) */
    float zh_nb_blk_lp;        /* Default ZH head non-blank blank-log-prob threshold (-0.10) */
    float en_nb_blk_lp;        /* Default EN head non-blank blank-log-prob threshold (-0.35) */
    float cross_head_alpha;  /* Symmetric cross-head non-blank suppression weight (default 0.30) */
    float en_prefix_min_avg; /* Min avg raw log-prob of first 2 phonemes for EN N>=6 (default -4.0;
                                <=-90 disables) */
    float en_prefix_min_tok; /* Min single-phoneme log-prob of first 2 phonemes for EN N>=6
                                (default -5.0; <=-90 disables) */
    int enable_fuzzy;        /* 1 = enable dialect fuzzy alternates */
    int mixed_require_all_heads; /* 1 = multi-head keywords require activity in every used head */
    int min_frames_per_tok;
    int max_frames_per_tok;
    int max_blank_gap;    /* Default syllable-head max blank gap (default 8 = 320ms) */
    int en_max_blank_gap; /* Default phoneme-head max blank gap (default 5 = 200ms) */
    int max_tok_stay;     /* Legacy Peak-Stay max stay frames per token (default 6) */
    int min_nb;           /* Default min non-blank frames in 1.0s sliding window (default 2) */
    int en_min_nb;        /* Default phoneme-head min non-blank frames for N>=5 (default 3) */
    int cooldown_frames;  /* Refractory period after trigger (default 35 = 1.4s) */
} xz_wake_decoder_cfg_t;

typedef struct {
    int id;
    int n_tokens;
    char label[48];
    uint16_t alt_tok[XZ_WAKE_MAX_KW_TOKENS][XZ_WAKE_MAX_ALT_TOKENS];
    float alt_pen[XZ_WAKE_MAX_KW_TOKENS][XZ_WAKE_MAX_ALT_TOKENS];
    uint8_t alt_cnt[XZ_WAKE_MAX_KW_TOKENS];
    uint8_t tok_head[XZ_WAKE_MAX_KW_TOKENS]; /* Head index (0..num_heads-1) per token */
    uint8_t head_mask;                       /* Bitmask of acoustic heads referenced by this kw */
    float custom_threshold;                  /* <= -90.0 uses global cfg.threshold */
    float sensitivity_offset;                /* Per-keyword offset (+stricter / -more sensitive) */
    uint8_t enabled;                         /* 1 = active, 0 = muted */

    /* Streaming CTC DP state: up to 2 * n_tokens + 1 states */
    float dp_score[2 * XZ_WAKE_MAX_KW_TOKENS + 1];
    float dp_prev_min[2 * XZ_WAKE_MAX_KW_TOKENS + 1];
    float dp_cur_peak[2 * XZ_WAKE_MAX_KW_TOKENS + 1];
    float dp_pref[2 * XZ_WAKE_MAX_KW_TOKENS + 1];
    float dp_pref_min[2 * XZ_WAKE_MAX_KW_TOKENS + 1];
    int32_t dp_start[2 * XZ_WAKE_MAX_KW_TOKENS + 1];
    int16_t dp_gap[2 * XZ_WAKE_MAX_KW_TOKENS + 1];
    uint8_t dp_nb[2 * XZ_WAKE_MAX_KW_TOKENS + 1];
    uint8_t dp_nb_mask[2 * XZ_WAKE_MAX_KW_TOKENS + 1];
} xz_wake_keyword_t;

typedef struct {
    xz_wake_decoder_cfg_t cfg;
    xz_wake_head_desc_t heads[XZ_WAKE_MAX_HEADS];
    int num_heads;

    xz_wake_keyword_t keywords[XZ_WAKE_MAX_KEYWORDS];
    int num_keywords;
    int32_t frame_idx;
    int32_t cooldown_until;
    float filler_prefix[XZ_WAKE_FILLER_HIST_LEN];
    float filler_cum;
    float last_best_score;
    int last_best_id;
    int last_dur_frames;
    int last_active_nb;
    float last_worst_token_lp;

    /* Scratch buffers stored inside struct (keeps audio task stack tiny!) */
    float scratch_eff_lp[XZ_WAKE_MAX_VOCAB_SIZE];
    float scratch_next_score[2 * XZ_WAKE_MAX_KW_TOKENS + 1];
    float scratch_next_prev_min[2 * XZ_WAKE_MAX_KW_TOKENS + 1];
    float scratch_next_cur_peak[2 * XZ_WAKE_MAX_KW_TOKENS + 1];
    float scratch_next_pref[2 * XZ_WAKE_MAX_KW_TOKENS + 1];
    float scratch_next_pref_min[2 * XZ_WAKE_MAX_KW_TOKENS + 1];
    int32_t scratch_next_start[2 * XZ_WAKE_MAX_KW_TOKENS + 1];
    int16_t scratch_next_gap[2 * XZ_WAKE_MAX_KW_TOKENS + 1];
    uint8_t scratch_next_nb[2 * XZ_WAKE_MAX_KW_TOKENS + 1];
    uint8_t scratch_next_nb_mask[2 * XZ_WAKE_MAX_KW_TOKENS + 1];
} xz_wake_decoder_t;

void xz_wake_decoder_default_cfg(xz_wake_decoder_cfg_t* cfg);
void xz_wake_decoder_init(xz_wake_decoder_t* dec, const xz_wake_decoder_cfg_t* cfg);
void xz_wake_decoder_reset(xz_wake_decoder_t* dec);
void xz_wake_decoder_clear_keywords(xz_wake_decoder_t* dec);

/*
 * Configure explicit Multi-Head acoustic descriptors (1..XZ_WAKE_MAX_HEADS).
 * If not called explicitly before stepping in MULTI_HEAD mode, Uni448 defaults
 * (Head 0 = "zh" [1..406, blank=0], Head 1 = "en" [406..445, blank=445]) are installed
 * automatically when vocab_size > XZ_WAKE_UNI448_EN_BLANK.
 */
int xz_wake_decoder_set_heads(xz_wake_decoder_t* dec, const xz_wake_head_desc_t* heads,
                              int num_heads);

/* Populate standard Uni448 v2 2-head descriptor table using dec->cfg head parameters. */
void xz_wake_decoder_init_uni448_heads(xz_wake_decoder_t* dec);

/* Find head index by language tag (e.g. "zh", "en", "ja"), or -1 if not found. */
int xz_wake_decoder_find_head(const xz_wake_decoder_t* dec, const char* lang);

/* Register a keyword using uint16 token IDs and optional flattened dialect alternates. */
int xz_wake_decoder_add_keyword_u16(xz_wake_decoder_t* dec, int id, const char* label,
                                    const uint16_t* tokens, int n_tokens, const uint16_t* alt_toks,
                                    const uint8_t* alt_cnts, int max_alts, float custom_threshold);

/* Legacy 112-vocab uint8 keyword registration. */
int xz_wake_decoder_add_keyword(xz_wake_decoder_t* dec, int id, const char* label,
                                const uint8_t* tokens, int n_tokens, float custom_threshold);

/* Runtime parameter setters (safe between frames; zero model reload) */
void xz_wake_decoder_set_sensitivity_offset(xz_wake_decoder_t* dec, float offset);
void xz_wake_decoder_set_cross_head_alpha(xz_wake_decoder_t* dec, float alpha);
void xz_wake_decoder_set_active_head_mask(xz_wake_decoder_t* dec, uint8_t head_mask);
void xz_wake_decoder_set_language_mode(xz_wake_decoder_t* dec, int language_mode);
int xz_wake_decoder_set_keyword_threshold(xz_wake_decoder_t* dec, int id, float custom_threshold);
int xz_wake_decoder_set_keyword_sensitivity(xz_wake_decoder_t* dec, int id, float offset);
int xz_wake_decoder_set_keyword_enabled(xz_wake_decoder_t* dec, int id, int enabled);

/*
 * Feed one 40 ms frame of log_softmax probabilities (length vocab_size).
 * Returns triggered keyword `id` (>= 0), or -1 if none triggered.
 */
int xz_wake_decoder_step(xz_wake_decoder_t* dec, const float* log_probs, int vocab_size,
                         float* out_score);

#ifdef __cplusplus
}
#endif

#endif /* XZ_WAKE_DECODER_H_ */
