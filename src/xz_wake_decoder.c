/*
 * xiaozhi-wake — Generalized Decoupled Multi-Head CTC-DP Wake-Word Decoder
 * Copyright (c) 2026 Terrence (https://github.com/78/xiaozhi-wake)
 * SPDX-License-Identifier: MIT
 */

#include "xz_wake_decoder.h"

#include <math.h>
#include <string.h>

#define XZ_NEG_INF (-1e9f)

/* Resolve which acoustic head owns token `tok` (defaults to head 0). */
static uint8_t resolve_token_head(const xz_wake_decoder_t* dec, uint16_t tok) {
    for (int h = 0; h < dec->num_heads; ++h) {
        const xz_wake_head_desc_t* hd = &dec->heads[h];
        if ((tok >= hd->start_id && tok < hd->end_id) || tok == hd->blank_id) {
            return (uint8_t)h;
        }
    }
    return 0;
}

static void refresh_keyword_heads(xz_wake_decoder_t* dec) {
    for (int k = 0; k < dec->num_keywords; ++k) {
        xz_wake_keyword_t* kw = &dec->keywords[k];
        uint8_t mask = 0;
        for (int i = 0; i < kw->n_tokens; ++i) {
            uint8_t h = resolve_token_head(dec, kw->alt_tok[i][0]);
            kw->tok_head[i] = h;
            mask |= (uint8_t)(1u << h);
        }
        kw->head_mask = mask ? mask : 1u;
    }
}

static void reset_kw_dp(xz_wake_keyword_t* kw, int decode_mode) {
    int n_states = 2 * kw->n_tokens + 1;
    for (int s = 0; s < n_states; ++s) {
        kw->dp_score[s] = XZ_NEG_INF;
        kw->dp_prev_min[s] = XZ_NEG_INF;
        kw->dp_cur_peak[s] = XZ_NEG_INF;
        kw->dp_pref[s] = 0.0f;
        kw->dp_pref_min[s] = 0.0f;
        kw->dp_start[s] = (decode_mode != XZ_WAKE_DECODE_PEAK_STAY) ? 0 : -1;
        kw->dp_gap[s] = 0;
        kw->dp_nb[s] = 0;
        kw->dp_nb_mask[s] = 0;
    }
    if (decode_mode == XZ_WAKE_DECODE_PEAK_STAY) {
        kw->dp_score[0] = 0.0f;
        kw->dp_prev_min[0] = 0.0f;
        kw->dp_cur_peak[0] = 0.0f;
        kw->dp_start[0] = 0;
        kw->dp_gap[0] = 0;
    }
}

void xz_wake_decoder_default_cfg(xz_wake_decoder_cfg_t* cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->decode_mode = XZ_WAKE_DECODE_MULTI_HEAD;
    cfg->active_head_mask = 0; /* Auto: infer active heads from enabled keywords */
    cfg->threshold = -2.85f;
    cfg->sensitivity_offset = 0.0f;
    cfg->min_token_floor = -7.0f;
    cfg->zh3_min_token_floor = -4.5f;
    cfg->en_min_token_floor = -6.5f;
    cfg->filler_beta = 0.0f;
    cfg->fuzzy_penalty = -1.20f;
    cfg->len_bias = -1.5f;
    cfg->blank_penalty = 0.05f;
    cfg->zh_nb_blk_lp = -0.10f;
    cfg->en_nb_blk_lp = -0.35f;
    cfg->cross_head_alpha = 0.30f;
    cfg->en_prefix_min_avg = -4.0f;
    cfg->en_prefix_min_tok = -5.0f;
    cfg->enable_fuzzy = 1;
    cfg->mixed_require_all_heads = 1;
    cfg->min_frames_per_tok = 1;
    cfg->max_frames_per_tok = 6;
    cfg->max_blank_gap = 8;
    cfg->en_max_blank_gap = 5;
    cfg->max_tok_stay = 6;
    cfg->min_nb = 2;
    cfg->en_min_nb = 3;
    cfg->cooldown_frames = 35;
}

void xz_wake_decoder_init_uni448_heads(xz_wake_decoder_t* dec) {
    if (!dec)
        return;
    xz_wake_head_desc_t heads[2];
    memset(heads, 0, sizeof(heads));

    /* Head 0: Chinese 405 whole-syllable head (blank=0, tokens 1..405) */
    memcpy(heads[0].lang, "zh", 3);
    heads[0].start_id = XZ_WAKE_UNI448_ZH_START;
    heads[0].end_id = XZ_WAKE_UNI448_ZH_END;
    heads[0].blank_id = XZ_WAKE_UNI448_ZH_BLANK;
    heads[0].granularity = XZ_WAKE_GRAN_SYLLABLE;
    heads[0].max_blank_gap = (uint8_t)((dec->cfg.max_blank_gap > 0) ? dec->cfg.max_blank_gap : 8);
    heads[0].min_nb = (uint8_t)((dec->cfg.min_nb >= 0) ? dec->cfg.min_nb : 2);
    heads[0].max_dur_mul = 9;
    heads[0].min_dur = 28;
    heads[0].max_dur_cap = 56;
    heads[0].nb_blank_thr = (dec->cfg.zh_nb_blk_lp < 0.0f) ? dec->cfg.zh_nb_blk_lp : -0.10f;
    heads[0].min_token_floor = (dec->cfg.min_token_floor < 0.0f) ? dec->cfg.min_token_floor : -7.0f;

    /* Head 1: English 39 ARPAbet phoneme head (blank=445, tokens 406..444) */
    memcpy(heads[1].lang, "en", 3);
    heads[1].start_id = XZ_WAKE_UNI448_EN_START;
    heads[1].end_id = XZ_WAKE_UNI448_EN_END;
    heads[1].blank_id = XZ_WAKE_UNI448_EN_BLANK;
    heads[1].granularity = XZ_WAKE_GRAN_PHONEME;
    heads[1].max_blank_gap =
        (uint8_t)((dec->cfg.en_max_blank_gap > 0) ? dec->cfg.en_max_blank_gap : 5);
    heads[1].min_nb = (uint8_t)((dec->cfg.en_min_nb >= 0) ? dec->cfg.en_min_nb : 3);
    heads[1].max_dur_mul = 5;
    heads[1].min_dur = 22;
    heads[1].max_dur_cap = 48;
    heads[1].nb_blank_thr = (dec->cfg.en_nb_blk_lp < 0.0f) ? dec->cfg.en_nb_blk_lp : -0.35f;
    heads[1].min_token_floor =
        (dec->cfg.en_min_token_floor < 0.0f) ? dec->cfg.en_min_token_floor : -6.5f;

    xz_wake_decoder_set_heads(dec, heads, 2);
}

int xz_wake_decoder_set_heads(xz_wake_decoder_t* dec, const xz_wake_head_desc_t* heads,
                              int num_heads) {
    if (!dec || !heads || num_heads <= 0 || num_heads > (int)XZ_WAKE_MAX_HEADS)
        return -1;
    memcpy(dec->heads, heads, (size_t)num_heads * sizeof(xz_wake_head_desc_t));
    dec->num_heads = num_heads;
    refresh_keyword_heads(dec);
    return 0;
}

int xz_wake_decoder_find_head(const xz_wake_decoder_t* dec, const char* lang) {
    if (!dec || !lang)
        return -1;
    for (int h = 0; h < dec->num_heads; ++h) {
        if (strncmp(dec->heads[h].lang, lang, sizeof(dec->heads[h].lang)) == 0) {
            return h;
        }
    }
    return -1;
}

void xz_wake_decoder_init(xz_wake_decoder_t* dec, const xz_wake_decoder_cfg_t* cfg) {
    memset(dec, 0, sizeof(*dec));
    if (cfg) {
        dec->cfg = *cfg;
    } else {
        xz_wake_decoder_default_cfg(&dec->cfg);
    }
    dec->last_best_score = XZ_NEG_INF;
    dec->last_best_id = -1;
    dec->last_dur_frames = 0;
    dec->last_active_nb = 0;
    dec->last_worst_token_lp = XZ_NEG_INF;
}

void xz_wake_decoder_reset(xz_wake_decoder_t* dec) {
    if (!dec)
        return;
    dec->frame_idx = 0;
    dec->cooldown_until = 0;
    dec->filler_cum = 0.0f;
    memset(dec->filler_prefix, 0, sizeof(dec->filler_prefix));
    dec->last_best_score = XZ_NEG_INF;
    dec->last_best_id = -1;
    dec->last_dur_frames = 0;
    dec->last_active_nb = 0;
    dec->last_worst_token_lp = XZ_NEG_INF;
    for (int i = 0; i < dec->num_keywords; ++i) {
        reset_kw_dp(&dec->keywords[i], dec->cfg.decode_mode);
    }
}

void xz_wake_decoder_clear_keywords(xz_wake_decoder_t* dec) {
    if (!dec)
        return;
    dec->num_keywords = 0;
    xz_wake_decoder_reset(dec);
}

int xz_wake_decoder_add_keyword_u16(xz_wake_decoder_t* dec, int id, const char* label,
                                    const uint16_t* tokens, int n_tokens, const uint16_t* alt_toks,
                                    const uint8_t* alt_cnts, int max_alts, float custom_threshold) {
    if (!dec || !tokens || n_tokens <= 0 || n_tokens > XZ_WAKE_MAX_KW_TOKENS)
        return -1;
    if (dec->num_keywords >= XZ_WAKE_MAX_KEYWORDS)
        return -1;
    /* In Multi-Head mode, state 0 restarts whenever lp0 >= s_stay0, capping path-local dp_nb at 1
     * for single-token keywords. Reject impossible N=1 registrations when effective min_nb > 1. */
    if (dec->cfg.decode_mode == XZ_WAKE_DECODE_MULTI_HEAD && n_tokens == 1) {
        int eff_min_nb = (dec->cfg.min_nb >= 0) ? dec->cfg.min_nb : 2;
        if (eff_min_nb > 1)
            return -1;
    }

    int idx = dec->num_keywords++;
    xz_wake_keyword_t* kw = &dec->keywords[idx];
    memset(kw, 0, sizeof(*kw));
    kw->id = id;
    kw->n_tokens = n_tokens;
    kw->custom_threshold = custom_threshold;
    kw->sensitivity_offset = 0.0f;
    kw->enabled = 1;
    if (label) {
        strncpy(kw->label, label, sizeof(kw->label) - 1);
    }

    uint8_t mask = 0;
    for (int i = 0; i < n_tokens; ++i) {
        uint16_t tok = tokens[i];
        kw->alt_tok[i][0] = tok;
        kw->alt_pen[i][0] = 0.0f;
        kw->alt_cnt[i] = 1;

        if (dec->cfg.enable_fuzzy && alt_toks && alt_cnts && max_alts > 0) {
            int na = alt_cnts[i];
            for (int a = 0; a < na && kw->alt_cnt[i] < XZ_WAKE_MAX_ALT_TOKENS; ++a) {
                uint16_t other = alt_toks[i * max_alts + a];
                if (other != 0 && other != tok) {
                    int c = kw->alt_cnt[i]++;
                    kw->alt_tok[i][c] = other;
                    kw->alt_pen[i][c] = dec->cfg.fuzzy_penalty;
                }
            }
        }
        uint8_t h = (dec->num_heads > 0) ? resolve_token_head(dec, tok) : 0;
        kw->tok_head[i] = h;
        mask |= (uint8_t)(1u << h);
    }
    kw->head_mask = mask ? mask : 1u;
    reset_kw_dp(kw, dec->cfg.decode_mode);
    return idx;
}

int xz_wake_decoder_add_keyword(xz_wake_decoder_t* dec, int id, const char* label,
                                const uint8_t* tokens, int n_tokens, float custom_threshold) {
    if (!tokens || n_tokens <= 0 || n_tokens > XZ_WAKE_MAX_KW_TOKENS)
        return -1;
    uint16_t tmp[XZ_WAKE_MAX_KW_TOKENS];
    for (int i = 0; i < n_tokens; ++i) {
        tmp[i] = tokens[i];
    }
    return xz_wake_decoder_add_keyword_u16(dec, id, label, tmp, n_tokens, NULL, NULL, 0,
                                           custom_threshold);
}

void xz_wake_decoder_set_sensitivity_offset(xz_wake_decoder_t* dec, float offset) {
    if (dec)
        dec->cfg.sensitivity_offset = offset;
}

void xz_wake_decoder_set_cross_head_alpha(xz_wake_decoder_t* dec, float alpha) {
    if (dec)
        dec->cfg.cross_head_alpha = (alpha > 0.0f) ? alpha : 0.0f;
}

void xz_wake_decoder_set_active_head_mask(xz_wake_decoder_t* dec, uint8_t head_mask) {
    if (dec)
        dec->cfg.active_head_mask = head_mask;
}

void xz_wake_decoder_set_language_mode(xz_wake_decoder_t* dec, int language_mode) {
    if (!dec)
        return;
    switch (language_mode) {
        case XZ_WAKE_LANG_ZH_ONLY:
            dec->cfg.active_head_mask = (uint8_t)(1u << 0);
            break;
        case XZ_WAKE_LANG_EN_ONLY:
            dec->cfg.active_head_mask = (uint8_t)(1u << 1);
            break;
        case XZ_WAKE_LANG_BILINGUAL:
            dec->cfg.active_head_mask = (uint8_t)((1u << 0) | (1u << 1));
            break;
        default:
            dec->cfg.active_head_mask = 0;
            break;
    }
}

int xz_wake_decoder_set_keyword_threshold(xz_wake_decoder_t* dec, int id, float custom_threshold) {
    if (!dec)
        return -1;
    for (int i = 0; i < dec->num_keywords; ++i) {
        if (dec->keywords[i].id == id) {
            dec->keywords[i].custom_threshold = custom_threshold;
            return 0;
        }
    }
    return -1;
}

int xz_wake_decoder_set_keyword_sensitivity(xz_wake_decoder_t* dec, int id, float offset) {
    if (!dec)
        return -1;
    for (int i = 0; i < dec->num_keywords; ++i) {
        if (dec->keywords[i].id == id) {
            dec->keywords[i].sensitivity_offset = offset;
            return 0;
        }
    }
    return -1;
}

int xz_wake_decoder_set_keyword_enabled(xz_wake_decoder_t* dec, int id, int enabled) {
    if (!dec)
        return -1;
    for (int i = 0; i < dec->num_keywords; ++i) {
        if (dec->keywords[i].id == id) {
            dec->keywords[i].enabled = enabled ? 1 : 0;
            if (!dec->keywords[i].enabled) {
                reset_kw_dp(&dec->keywords[i], dec->cfg.decode_mode);
            }
            return 0;
        }
    }
    return -1;
}

static inline float eval_kw_token_lp(const xz_wake_keyword_t* kw, int tok_pos,
                                     const float* log_probs, int vocab_size) {
    float best = XZ_NEG_INF;
    int cnt = kw->alt_cnt[tok_pos];
    for (int a = 0; a < cnt; ++a) {
        int tid = kw->alt_tok[tok_pos][a];
        if (tid < vocab_size) {
            float v = log_probs[tid] + kw->alt_pen[tok_pos][a];
            if (v > best)
                best = v;
        }
    }
    return best;
}

static int count_bits_u8(uint8_t m) {
    int c = 0;
    while (m) {
        c += (m & 1u);
        m >>= 1;
    }
    return c;
}

static void ensure_heads_initialized(xz_wake_decoder_t* dec, int vocab_size) {
    if (dec->num_heads > 0)
        return;
    if (dec->cfg.decode_mode == XZ_WAKE_DECODE_MULTI_HEAD &&
        vocab_size > (int)XZ_WAKE_UNI448_EN_BLANK) {
        xz_wake_decoder_init_uni448_heads(dec);
    } else {
        xz_wake_head_desc_t h0;
        memset(&h0, 0, sizeof(h0));
        memcpy(h0.lang, "default", 8);
        h0.start_id = 1;
        h0.end_id = (uint16_t)vocab_size;
        h0.blank_id = 0;
        h0.granularity = XZ_WAKE_GRAN_SYLLABLE;
        h0.max_blank_gap = (uint8_t)((dec->cfg.max_blank_gap > 0) ? dec->cfg.max_blank_gap : 8);
        h0.min_nb = (uint8_t)((dec->cfg.min_nb >= 0) ? dec->cfg.min_nb : 2);
        h0.max_dur_mul = 9;
        h0.min_dur = 28;
        h0.max_dur_cap = 56;
        h0.nb_blank_thr = (dec->cfg.zh_nb_blk_lp < 0.0f) ? dec->cfg.zh_nb_blk_lp : -0.10f;
        h0.min_token_floor = (dec->cfg.min_token_floor < 0.0f) ? dec->cfg.min_token_floor : -7.0f;
        xz_wake_decoder_set_heads(dec, &h0, 1);
    }
}

/*
 * Generalized Decoupled Multi-Head CTC-DP Decoder (1..8 acoustic heads):
 *   - Lazy head execution: skips softmax & activity tracking for unused heads.
 *   - Per-head independent blank, granularity (syllable vs phoneme), blank-gap & duration bounds.
 *   - Multi-head mixed keywords require real non-blank activity across every referenced head.
 */
static int step_multi_head(xz_wake_decoder_t* dec, const float* log_probs, int vocab_size,
                           float* out_score) {
    ensure_heads_initialized(dec, vocab_size);

    const int32_t t = dec->frame_idx;
    const int n_heads = dec->num_heads;
    const uint8_t forced_mask = dec->cfg.active_head_mask;
    const float blank_pen = dec->cfg.blank_penalty;
    const int global_min_nb = (dec->cfg.min_nb >= 0) ? dec->cfg.min_nb : 2;

    uint8_t needed_mask = forced_mask;
    if (needed_mask == 0) {
        for (int k = 0; k < dec->num_keywords; ++k) {
            if (dec->keywords[k].enabled && dec->keywords[k].n_tokens > 0) {
                needed_mask |= dec->keywords[k].head_mask;
            }
        }
    }

    const float cross_alpha = (dec->cfg.cross_head_alpha > 0.0f) ? dec->cfg.cross_head_alpha : 0.0f;

    float head_boost[XZ_WAKE_MAX_HEADS];
    float head_lp_blk[XZ_WAKE_MAX_HEADS];
    float head_indep_nb[XZ_WAKE_MAX_HEADS];
    float head_cross_pen[XZ_WAKE_MAX_HEADS];
    uint8_t head_is_nb[XZ_WAKE_MAX_HEADS];
    for (int h = 0; h < n_heads; ++h) {
        head_boost[h] = 0.0f;
        head_lp_blk[h] = -blank_pen;
        head_indep_nb[h] = 0.0f;
        head_cross_pen[h] = 0.0f;
        head_is_nb[h] = 0;

        const xz_wake_head_desc_t* hd = &dec->heads[h];
        int blk_id = (hd->blank_id < vocab_size) ? hd->blank_id : 0;
        int v_start = hd->start_id;
        int v_end = (hd->end_id <= vocab_size) ? hd->end_id : vocab_size;
        const int head_needed = (needed_mask & (1u << h)) != 0;

        if (head_needed || (cross_alpha > 0.0f && n_heads >= 2)) {
            float max_v = log_probs[blk_id];
            int argmax_v = blk_id;
            for (int v = v_start; v < v_end; ++v) {
                if (log_probs[v] > max_v) {
                    max_v = log_probs[v];
                    argmax_v = v;
                }
            }
            float sum_e = 0.0f;
            if (log_probs[blk_id] - max_v >= -14.0f) {
                sum_e += expf(log_probs[blk_id] - max_v);
            }
            for (int v = v_start; v < v_end; ++v) {
                if (v == blk_id)
                    continue;
                float d = log_probs[v] - max_v;
                if (d >= -14.0f) {
                    sum_e += expf(d);
                }
            }
            float lse = (sum_e > 0.0f) ? (max_v + logf(sum_e)) : 0.0f;
            float indep_blk_lp = log_probs[blk_id] - lse;
            if (indep_blk_lp > 0.0f)
                indep_blk_lp = 0.0f;
            if (cross_alpha > 0.0f && n_heads >= 2) {
                float p_blk = expf(indep_blk_lp);
                head_indep_nb[h] = (p_blk < 1.0f) ? (1.0f - p_blk) : 0.0f;
            }
            if (head_needed) {
                float b = -lse;
                head_boost[h] = (b > 0.0f) ? b : 0.0f;
                float blk_lp = log_probs[blk_id] + head_boost[h];
                if (hd->granularity == XZ_WAKE_GRAN_PHONEME) {
                    head_is_nb[h] = (blk_lp < hd->nb_blank_thr && argmax_v != blk_id) ? 1 : 0;
                } else {
                    head_is_nb[h] = (blk_lp < hd->nb_blank_thr) ? 1 : 0;
                }
                float lb = blk_lp - blank_pen;
                head_lp_blk[h] = (lb > -blank_pen) ? -blank_pen : lb;
            }
        }
    }

    /* Bias-invariant cross-head suppression using each head's independent non-blank probability
     * (1 - exp(indep_blk_lp)), immune to blank-bias drift across independently trained heads. */
    if (cross_alpha > 0.0f && n_heads >= 2) {
        for (int h = 0; h < n_heads; ++h) {
            if (!(needed_mask & (1u << h)))
                continue;
            float other_nb = 0.0f;
            for (int j = 0; j < n_heads; ++j) {
                if (j != h && head_indep_nb[j] > other_nb) {
                    other_nb = head_indep_nb[j];
                }
            }
            if (other_nb > 0.05f) {
                float ratio = (head_indep_nb[h] + 0.05f) / (head_indep_nb[h] + other_nb + 0.05f);
                float lp_r = logf(ratio);
                if (lp_r < -4.0f)
                    lp_r = -4.0f;
                head_cross_pen[h] = cross_alpha * lp_r;
            }
        }
    }

    int triggered_id = -1;
    float best_trig_score = XZ_NEG_INF;
    int trig_dur = 0;
    int trig_nb = 0;
    float trig_worst = XZ_NEG_INF;

    float best_score = XZ_NEG_INF;
    int best_id = -1;
    int best_dur = 0;
    int best_nb = 0;
    float best_worst = XZ_NEG_INF;

    for (int k = 0; k < dec->num_keywords; ++k) {
        xz_wake_keyword_t* kw = &dec->keywords[k];
        const int N = kw->n_tokens;
        if (!kw->enabled || N < 1)
            continue;
        if (forced_mask != 0 && (kw->head_mask & ~forced_mask) != 0)
            continue;

        const int S = 2 * N - 1;
        const int n_used_heads = count_bits_u8(kw->head_mask);
        const int is_mixed = (n_used_heads >= 2);
        const xz_wake_head_desc_t* primary_hd = &dec->heads[kw->tok_head[0]];

        /* Span and duration bounds derived from referenced head descriptor(s) */
        int max_dur;
        if (!is_mixed) {
            int mul = primary_hd->max_dur_mul ? primary_hd->max_dur_mul : 9;
            int mn = primary_hd->min_dur ? primary_hd->min_dur : 28;
            int cap = primary_hd->max_dur_cap ? primary_hd->max_dur_cap : 56;
            max_dur = (N * mul > mn) ? (N * mul) : mn;
            if (max_dur > cap)
                max_dur = cap;
        } else {
            max_dur = (N * 9 > 28) ? (N * 9) : 28;
            if (max_dur > 56)
                max_dur = 56;
        }

        /* Activity, duration, and prefix support requirements */
        int eff_min_nb = global_min_nb;
        if (!is_mixed && primary_hd->granularity == XZ_WAKE_GRAN_PHONEME && N >= 5 &&
            global_min_nb > 0 && (int)primary_hd->min_nb > eff_min_nb) {
            eff_min_nb = (int)primary_hd->min_nb;
        } else if (!is_mixed && primary_hd->granularity == XZ_WAKE_GRAN_SYLLABLE && N >= 4 &&
                   global_min_nb > 0 && eff_min_nb < 3) {
            eff_min_nb = 3;
        }
        int min_dur = N;
        if (!is_mixed && primary_hd->granularity == XZ_WAKE_GRAN_SYLLABLE && N >= 3) {
            min_dur = 2 * N - 1;
        } else if (!is_mixed && primary_hd->granularity == XZ_WAKE_GRAN_PHONEME && N >= 6) {
            min_dur = (7 * N) / 4; /* 1.75 * N: N=6->10 (400ms), N=7->12, N=8->14 (560ms) */
        }
        if (min_dur > max_dur)
            min_dur = max_dur;
        const int pref_k =
            (!is_mixed && primary_hd->granularity == XZ_WAKE_GRAN_PHONEME && N >= 6 &&
             (dec->cfg.en_prefix_min_avg > -90.0f || dec->cfg.en_prefix_min_tok > -90.0f))
                ? 2
                : 0;

        float* ns = dec->scratch_next_score;
        float* npm = dec->scratch_next_prev_min;
        float* ncp = dec->scratch_next_cur_peak;
        float* npref = dec->scratch_next_pref;
        float* npref_min = dec->scratch_next_pref_min;
        int32_t* ndur = dec->scratch_next_start;
        int16_t* ngap = dec->scratch_next_gap;
        uint8_t* nnb = dec->scratch_next_nb;
        uint8_t* nnbm = dec->scratch_next_nb_mask;

        for (int s = 0; s < S; ++s) {
            ns[s] = XZ_NEG_INF;
            npm[s] = XZ_NEG_INF;
            ncp[s] = XZ_NEG_INF;
            npref[s] = 0.0f;
            npref_min[s] = 0.0f;
            ndur[s] = 0;
            ngap[s] = 0;
            nnb[s] = 0;
            nnbm[s] = 0;
        }

        /* State 0: token 0 (free start or stay) */
        uint8_t h0_tok = kw->tok_head[0];
        uint8_t nb0_inc = head_is_nb[h0_tok];
        uint8_t nbm0_inc = nb0_inc ? (uint8_t)(1u << h0_tok) : 0u;
        float raw0 = eval_kw_token_lp(kw, 0, log_probs, vocab_size) + head_boost[h0_tok];
        if (raw0 > 0.0f)
            raw0 = 0.0f;
        float lp0 = raw0 + head_cross_pen[h0_tok];
        float s_stay0 = (kw->dp_score[0] > XZ_NEG_INF * 0.5f && kw->dp_start[0] < max_dur)
                            ? (kw->dp_score[0] + lp0)
                            : XZ_NEG_INF;
        if (lp0 >= s_stay0) {
            ns[0] = lp0;
            ncp[0] = raw0;
            npm[0] = 0.0f;
            npref[0] = 0.0f;
            npref_min[0] = 0.0f;
            ndur[0] = 1;
            ngap[0] = 0;
            nnb[0] = nb0_inc;
            nnbm[0] = nbm0_inc;
        } else {
            ns[0] = s_stay0;
            ncp[0] = (raw0 > kw->dp_cur_peak[0]) ? raw0 : kw->dp_cur_peak[0];
            npm[0] = 0.0f;
            npref[0] = 0.0f;
            npref_min[0] = 0.0f;
            ndur[0] = kw->dp_start[0] + 1;
            ngap[0] = 0;
            uint8_t cnb = kw->dp_nb[0];
            nnb[0] = (cnb < 255) ? (uint8_t)(cnb + nb0_inc) : 255;
            nnbm[0] = (uint8_t)(kw->dp_nb_mask[0] | nbm0_inc);
        }

        for (int i = 0; i < N; ++i) {
            if (i > 0) {
                int s = 2 * i;
                uint8_t hi_tok = kw->tok_head[i];
                uint8_t nbi_inc = head_is_nb[hi_tok];
                uint8_t nbmi_inc = nbi_inc ? (uint8_t)(1u << hi_tok) : 0u;
                float rawi = eval_kw_token_lp(kw, i, log_probs, vocab_size) + head_boost[hi_tok];
                if (rawi > 0.0f)
                    rawi = 0.0f;
                float lpi = rawi + head_cross_pen[hi_tok];
                float bs = XZ_NEG_INF, bcp = XZ_NEG_INF, bpm = XZ_NEG_INF, bpref = 0.0f,
                      bpref_min = 0.0f;
                int32_t bd = 0;
                uint8_t bnb = 0, bnbm = 0;

                if (kw->dp_score[s] > XZ_NEG_INF * 0.5f && kw->dp_start[s] < max_dur) {
                    float cand = kw->dp_score[s] + lpi;
                    if (cand > bs) {
                        bs = cand;
                        bd = kw->dp_start[s] + 1;
                        bcp = (rawi > kw->dp_cur_peak[s]) ? rawi : kw->dp_cur_peak[s];
                        bpm = kw->dp_prev_min[s];
                        bpref = kw->dp_pref[s];
                        bpref_min = kw->dp_pref_min[s];
                        uint8_t cnb = kw->dp_nb[s];
                        bnb = (cnb < 255) ? (uint8_t)(cnb + nbi_inc) : 255;
                        bnbm = (uint8_t)(kw->dp_nb_mask[s] | nbmi_inc);
                    }
                }
                if (kw->dp_score[s - 1] > XZ_NEG_INF * 0.5f && kw->dp_start[s - 1] < max_dur) {
                    float cand = kw->dp_score[s - 1] + lpi;
                    if (cand > bs) {
                        bs = cand;
                        bd = kw->dp_start[s - 1] + 1;
                        bcp = rawi;
                        bpm = kw->dp_prev_min[s - 1];
                        bpref = kw->dp_pref[s - 1];
                        bpref_min = kw->dp_pref_min[s - 1];
                        uint8_t cnb = kw->dp_nb[s - 1];
                        bnb = (cnb < 255) ? (uint8_t)(cnb + nbi_inc) : 255;
                        bnbm = (uint8_t)(kw->dp_nb_mask[s - 1] | nbmi_inc);
                    }
                }
                if (kw->alt_tok[i][0] != kw->alt_tok[i - 1][0] &&
                    kw->dp_score[s - 2] > XZ_NEG_INF * 0.5f && kw->dp_start[s - 2] < max_dur) {
                    float cand = kw->dp_score[s - 2] + lpi;
                    if (cand > bs) {
                        bs = cand;
                        bd = kw->dp_start[s - 2] + 1;
                        bcp = rawi;
                        bpm = (kw->dp_cur_peak[s - 2] < kw->dp_prev_min[s - 2])
                                  ? kw->dp_cur_peak[s - 2]
                                  : kw->dp_prev_min[s - 2];
                        bpref =
                            kw->dp_pref[s - 2] + ((i - 1 < pref_k) ? kw->dp_cur_peak[s - 2] : 0.0f);
                        bpref_min =
                            (i - 1 < pref_k)
                                ? ((i - 1 == 0) ? kw->dp_cur_peak[s - 2]
                                                : ((kw->dp_cur_peak[s - 2] < kw->dp_pref_min[s - 2])
                                                       ? kw->dp_cur_peak[s - 2]
                                                       : kw->dp_pref_min[s - 2]))
                                : kw->dp_pref_min[s - 2];
                        uint8_t cnb = kw->dp_nb[s - 2];
                        bnb = (cnb < 255) ? (uint8_t)(cnb + nbi_inc) : 255;
                        bnbm = (uint8_t)(kw->dp_nb_mask[s - 2] | nbmi_inc);
                    }
                }
                ns[s] = bs;
                ncp[s] = bcp;
                npm[s] = bpm;
                npref[s] = bpref;
                npref_min[s] = bpref_min;
                ndur[s] = bd;
                ngap[s] = 0;
                nnb[s] = bnb;
                nnbm[s] = bnbm;
            }
            if (i < N - 1) {
                int sb = 2 * i + 1;
                float bs = XZ_NEG_INF, bpm = XZ_NEG_INF, bpref = 0.0f, bpref_min = 0.0f;
                int32_t bd = 0;
                int16_t bg = 0;
                uint8_t bnb = 0, bnbm = 0;

                uint8_t h0 = kw->tok_head[i];
                uint8_t h1 = kw->tok_head[i + 1];
                float step_blk;
                int step_gap_lim;
                uint8_t nbb_inc, nbmb_inc;
                if (h0 == h1) {
                    step_blk = head_lp_blk[h0];
                    step_gap_lim = dec->heads[h0].max_blank_gap ? dec->heads[h0].max_blank_gap : 8;
                    nbb_inc = head_is_nb[h0];
                    nbmb_inc = nbb_inc ? (uint8_t)(1u << h0) : 0u;
                } else {
                    step_blk =
                        (head_lp_blk[h0] > head_lp_blk[h1]) ? head_lp_blk[h0] : head_lp_blk[h1];
                    int g0 = dec->heads[h0].max_blank_gap ? dec->heads[h0].max_blank_gap : 8;
                    int g1 = dec->heads[h1].max_blank_gap ? dec->heads[h1].max_blank_gap : 8;
                    step_gap_lim = (g0 > g1) ? g0 : g1;
                    nbb_inc = (head_is_nb[h0] | head_is_nb[h1]) ? 1u : 0u;
                    nbmb_inc = (uint8_t)((head_is_nb[h0] ? (1u << h0) : 0u) |
                                         (head_is_nb[h1] ? (1u << h1) : 0u));
                }

                if (kw->dp_score[sb] > XZ_NEG_INF * 0.5f && kw->dp_gap[sb] < step_gap_lim &&
                    kw->dp_start[sb] < max_dur) {
                    float cand = kw->dp_score[sb] + step_blk;
                    if (cand > bs) {
                        bs = cand;
                        bd = kw->dp_start[sb] + 1;
                        bg = kw->dp_gap[sb] + 1;
                        bpm = kw->dp_prev_min[sb];
                        bpref = kw->dp_pref[sb];
                        bpref_min = kw->dp_pref_min[sb];
                        uint8_t cnb = kw->dp_nb[sb];
                        bnb = (cnb < 255) ? (uint8_t)(cnb + nbb_inc) : 255;
                        bnbm = (uint8_t)(kw->dp_nb_mask[sb] | nbmb_inc);
                    }
                }
                if (kw->dp_score[sb - 1] > XZ_NEG_INF * 0.5f && kw->dp_start[sb - 1] < max_dur) {
                    float cand = kw->dp_score[sb - 1] + step_blk;
                    if (cand > bs) {
                        bs = cand;
                        bd = kw->dp_start[sb - 1] + 1;
                        bg = 1;
                        bpm = (kw->dp_cur_peak[sb - 1] < kw->dp_prev_min[sb - 1])
                                  ? kw->dp_cur_peak[sb - 1]
                                  : kw->dp_prev_min[sb - 1];
                        bpref =
                            kw->dp_pref[sb - 1] + ((i < pref_k) ? kw->dp_cur_peak[sb - 1] : 0.0f);
                        bpref_min =
                            (i < pref_k)
                                ? ((i == 0) ? kw->dp_cur_peak[sb - 1]
                                            : ((kw->dp_cur_peak[sb - 1] < kw->dp_pref_min[sb - 1])
                                                   ? kw->dp_cur_peak[sb - 1]
                                                   : kw->dp_pref_min[sb - 1]))
                                : kw->dp_pref_min[sb - 1];
                        uint8_t cnb = kw->dp_nb[sb - 1];
                        bnb = (cnb < 255) ? (uint8_t)(cnb + nbb_inc) : 255;
                        bnbm = (uint8_t)(kw->dp_nb_mask[sb - 1] | nbmb_inc);
                    }
                }
                ns[sb] = bs;
                npm[sb] = bpm;
                npref[sb] = bpref;
                npref_min[sb] = bpref_min;
                ndur[sb] = bd;
                ngap[sb] = bg;
                nnb[sb] = bnb;
                nnbm[sb] = bnbm;
            }
        }

        memcpy(kw->dp_score, ns, (size_t)S * sizeof(float));
        memcpy(kw->dp_prev_min, npm, (size_t)S * sizeof(float));
        memcpy(kw->dp_cur_peak, ncp, (size_t)S * sizeof(float));
        memcpy(kw->dp_pref, npref, (size_t)S * sizeof(float));
        memcpy(kw->dp_pref_min, npref_min, (size_t)S * sizeof(float));
        memcpy(kw->dp_start, ndur, (size_t)S * sizeof(int32_t));
        memcpy(kw->dp_gap, ngap, (size_t)S * sizeof(int16_t));
        memcpy(kw->dp_nb, nnb, (size_t)S * sizeof(uint8_t));
        memcpy(kw->dp_nb_mask, nnbm, (size_t)S * sizeof(uint8_t));

        int fend = S - 1;
        int active_nb = (int)kw->dp_nb[fend];
        int nb_ok = (active_nb >= eff_min_nb);
        if (is_mixed && dec->cfg.mixed_require_all_heads && global_min_nb > 0) {
            if ((kw->dp_nb_mask[fend] & kw->head_mask) != kw->head_mask) {
                nb_ok = 0;
            }
        }
        int pref_ok = 1;
        if (pref_k > 0) {
            if (dec->cfg.en_prefix_min_avg > -90.0f &&
                kw->dp_pref[fend] < dec->cfg.en_prefix_min_avg * (float)pref_k) {
                pref_ok = 0;
            }
            if (dec->cfg.en_prefix_min_tok > -90.0f &&
                kw->dp_pref_min[fend] < dec->cfg.en_prefix_min_tok) {
                pref_ok = 0;
            }
        }
        if (kw->dp_score[fend] > XZ_NEG_INF * 0.5f && kw->dp_start[fend] >= min_dur && nb_ok &&
            pref_ok) {
            float worst = (kw->dp_cur_peak[fend] < kw->dp_prev_min[fend]) ? kw->dp_cur_peak[fend]
                                                                          : kw->dp_prev_min[fend];
            float floor_req = (!is_mixed && primary_hd->min_token_floor < 0.0f)
                                  ? primary_hd->min_token_floor
                                  : dec->cfg.min_token_floor;
            if (!is_mixed && primary_hd->granularity == XZ_WAKE_GRAN_SYLLABLE && N == 3 &&
                dec->cfg.zh3_min_token_floor > -90.0f && floor_req > -90.0f &&
                floor_req < dec->cfg.zh3_min_token_floor) {
                floor_req = dec->cfg.zh3_min_token_floor;
            }
            if (N <= 2 && floor_req < -7.5f) {
                floor_req = -7.5f;
            }
            if (worst >= floor_req) {
                float sc = kw->dp_score[fend] / (float)N;
                if (sc > best_score) {
                    best_score = sc;
                    best_id = kw->id;
                    best_dur = (int)kw->dp_start[fend];
                    best_nb = active_nb;
                    best_worst = worst;
                }
                float base_thr =
                    (kw->custom_threshold > -90.0f) ? kw->custom_threshold : dec->cfg.threshold;
                float thr = base_thr + dec->cfg.sensitivity_offset + kw->sensitivity_offset;
                if (sc >= thr && t >= dec->cooldown_until) {
                    if (triggered_id < 0 || sc > best_trig_score) {
                        triggered_id = kw->id;
                        best_trig_score = sc;
                        trig_dur = (int)kw->dp_start[fend];
                        trig_nb = active_nb;
                        trig_worst = worst;
                    }
                }
            }
        }
    }

    if (triggered_id >= 0) {
        dec->last_best_score = best_trig_score;
        dec->last_best_id = triggered_id;
        dec->last_dur_frames = trig_dur;
        dec->last_active_nb = trig_nb;
        dec->last_worst_token_lp = trig_worst;
        if (out_score)
            *out_score = best_trig_score;
    } else {
        dec->last_best_score = best_score;
        dec->last_best_id = best_id;
        dec->last_dur_frames = best_dur;
        dec->last_active_nb = best_nb;
        dec->last_worst_token_lp = best_worst;
        if (out_score)
            *out_score = best_score;
    }

    dec->frame_idx++;
    if (triggered_id >= 0) {
        dec->cooldown_until = dec->frame_idx + dec->cfg.cooldown_frames;
        for (int k = 0; k < dec->num_keywords; ++k) {
            reset_kw_dp(&dec->keywords[k], dec->cfg.decode_mode);
        }
    }
    return triggered_id;
}

/* Legacy Peak-Stay CTC decoder (for 112-vocab v1 models) */
static int step_peak_stay(xz_wake_decoder_t* dec, const float* log_probs, int vocab_size,
                          float* out_score) {
    const int32_t t = dec->frame_idx;
    float blank_lp = log_probs[0];
    float best_any = blank_lp;
    for (int v = 1; v < vocab_size; ++v) {
        if (log_probs[v] > best_any)
            best_any = log_probs[v];
    }
    dec->filler_cum += best_any;
    dec->filler_prefix[t & (XZ_WAKE_FILLER_HIST_LEN - 1)] = dec->filler_cum;

    int triggered_id = -1;
    float best_trig_score = XZ_NEG_INF;
    int trig_dur = 0;
    float trig_worst = XZ_NEG_INF;
    float best_score = XZ_NEG_INF;
    int best_id = -1;
    int best_dur = 0;
    float best_worst = XZ_NEG_INF;
    const int max_blank_gap = dec->cfg.max_blank_gap;
    const int max_tok_stay = dec->cfg.max_tok_stay;

    for (int k = 0; k < dec->num_keywords; ++k) {
        xz_wake_keyword_t* kw = &dec->keywords[k];
        if (!kw->enabled)
            continue;
        const int L = kw->n_tokens;
        const int S = 2 * L + 1;

        float* next_score = dec->scratch_next_score;
        float* next_prev_min = dec->scratch_next_prev_min;
        float* next_cur_peak = dec->scratch_next_cur_peak;
        int32_t* next_start = dec->scratch_next_start;
        int16_t* next_gap = dec->scratch_next_gap;

        next_score[0] = 0.0f;
        next_prev_min[0] = 0.0f;
        next_cur_peak[0] = 0.0f;
        next_start[0] = t + 1;
        next_gap[0] = 0;

        for (int s = 1; s < S; ++s) {
            int is_tok = (s & 1);
            int tok_pos = s >> 1;

            if (is_tok) {
                float tok_lp = eval_kw_token_lp(kw, tok_pos, log_probs, vocab_size);
                float best_sc = XZ_NEG_INF, best_pm = XZ_NEG_INF, best_cp = XZ_NEG_INF;
                int32_t best_st = -1;
                int16_t best_g = 0;

                if (kw->dp_score[s] > XZ_NEG_INF * 0.5f &&
                    (max_tok_stay <= 0 || kw->dp_gap[s] < max_tok_stay)) {
                    float prev_cp = kw->dp_cur_peak[s];
                    float cp = (tok_lp > prev_cp) ? tok_lp : prev_cp;
                    float upgrade = (tok_lp > prev_cp) ? (tok_lp - prev_cp) : 0.0f;
                    float guard = (tok_lp < best_any) ? (tok_lp - best_any) : 0.0f;
                    best_sc = kw->dp_score[s] + upgrade + guard;
                    best_pm = kw->dp_prev_min[s];
                    best_cp = cp;
                    best_st = kw->dp_start[s];
                    best_g = kw->dp_gap[s] + 1;
                }
                if (kw->dp_score[s - 1] > XZ_NEG_INF * 0.5f) {
                    float sc = kw->dp_score[s - 1] + tok_lp;
                    if (sc > best_sc) {
                        best_sc = sc;
                        best_pm = (s == 1) ? 0.0f : kw->dp_prev_min[s - 1];
                        best_cp = tok_lp;
                        best_st = (s == 1) ? t : kw->dp_start[s - 1];
                        best_g = 1;
                    }
                }
                if (s >= 3 && kw->alt_tok[tok_pos][0] != kw->alt_tok[tok_pos - 1][0] &&
                    kw->dp_score[s - 2] > XZ_NEG_INF * 0.5f) {
                    float sc = kw->dp_score[s - 2] + tok_lp;
                    if (sc > best_sc) {
                        float prev_done_min = (s == 3)
                                                  ? kw->dp_cur_peak[s - 2]
                                                  : (kw->dp_cur_peak[s - 2] < kw->dp_prev_min[s - 2]
                                                         ? kw->dp_cur_peak[s - 2]
                                                         : kw->dp_prev_min[s - 2]);
                        best_sc = sc;
                        best_pm = prev_done_min;
                        best_cp = tok_lp;
                        best_st = kw->dp_start[s - 2];
                        best_g = 1;
                    }
                }
                next_score[s] = best_sc;
                next_prev_min[s] = best_pm;
                next_cur_peak[s] = best_cp;
                next_start[s] = best_st;
                next_gap[s] = best_g;
            } else {
                if (s == S - 1) {
                    next_score[s] = XZ_NEG_INF;
                    next_prev_min[s] = XZ_NEG_INF;
                    next_cur_peak[s] = XZ_NEG_INF;
                    next_start[s] = -1;
                    next_gap[s] = 0;
                    continue;
                }
                float best_sc = XZ_NEG_INF, best_pm = XZ_NEG_INF;
                int32_t best_st = -1;
                int16_t best_g = 0;
                if (kw->dp_score[s] > XZ_NEG_INF * 0.5f &&
                    (max_blank_gap <= 0 || kw->dp_gap[s] < max_blank_gap)) {
                    best_sc = kw->dp_score[s] + blank_lp;
                    best_pm = kw->dp_prev_min[s];
                    best_st = kw->dp_start[s];
                    best_g = kw->dp_gap[s] + 1;
                }
                if (kw->dp_score[s - 1] > XZ_NEG_INF * 0.5f) {
                    float sc = kw->dp_score[s - 1] + blank_lp;
                    if (sc > best_sc) {
                        float done_min = (s == 2) ? kw->dp_cur_peak[s - 1]
                                                  : (kw->dp_cur_peak[s - 1] < kw->dp_prev_min[s - 1]
                                                         ? kw->dp_cur_peak[s - 1]
                                                         : kw->dp_prev_min[s - 1]);
                        best_sc = sc;
                        best_pm = done_min;
                        best_st = kw->dp_start[s - 1];
                        best_g = 1;
                    }
                }
                next_score[s] = best_sc;
                next_prev_min[s] = best_pm;
                next_cur_peak[s] = 0.0f;
                next_start[s] = best_st;
                next_gap[s] = best_g;
            }
        }

        memcpy(kw->dp_score, next_score, (size_t)S * sizeof(float));
        memcpy(kw->dp_prev_min, next_prev_min, (size_t)S * sizeof(float));
        memcpy(kw->dp_cur_peak, next_cur_peak, (size_t)S * sizeof(float));
        memcpy(kw->dp_start, next_start, (size_t)S * sizeof(int32_t));
        memcpy(kw->dp_gap, next_gap, (size_t)S * sizeof(int16_t));

        const int end_s = S - 2;
        float end_score = kw->dp_score[end_s];
        int32_t st_f = kw->dp_start[end_s];

        if (end_score > XZ_NEG_INF * 0.5f && st_f >= 0) {
            float true_min = (L == 1) ? kw->dp_cur_peak[end_s]
                                      : (kw->dp_cur_peak[end_s] < kw->dp_prev_min[end_s]
                                             ? kw->dp_cur_peak[end_s]
                                             : kw->dp_prev_min[end_s]);
            int dur = (t - st_f) + 1;
            int min_dur = L * dec->cfg.min_frames_per_tok;
            int max_dur = L * dec->cfg.max_frames_per_tok;
            if (max_dur >= XZ_WAKE_FILLER_HIST_LEN - 2)
                max_dur = XZ_WAKE_FILLER_HIST_LEN - 2;

            if (dur >= min_dur && dur <= max_dur && true_min >= dec->cfg.min_token_floor) {
                float num = end_score;
                if (dec->cfg.filler_beta != 0.0f) {
                    float filler_prev =
                        (st_f > 0) ? dec->filler_prefix[(st_f - 1) & (XZ_WAKE_FILLER_HIST_LEN - 1)]
                                   : 0.0f;
                    num -= dec->cfg.filler_beta * (dec->filler_cum - filler_prev);
                }
                float denom = (float)L + dec->cfg.len_bias;
                if (denom < 1.0f)
                    denom = 1.0f;
                float sc = num / denom;
                if (sc > best_score) {
                    best_score = sc;
                    best_id = kw->id;
                    best_dur = dur;
                    best_worst = true_min;
                }
                float base_thr =
                    (kw->custom_threshold > -90.0f) ? kw->custom_threshold : dec->cfg.threshold;
                float thr = base_thr + dec->cfg.sensitivity_offset + kw->sensitivity_offset;
                if (sc >= thr && t >= dec->cooldown_until) {
                    if (triggered_id < 0 || sc > best_trig_score) {
                        triggered_id = kw->id;
                        best_trig_score = sc;
                        trig_dur = dur;
                        trig_worst = true_min;
                    }
                }
            }
        }
    }

    if (triggered_id >= 0) {
        dec->last_best_score = best_trig_score;
        dec->last_best_id = triggered_id;
        dec->last_dur_frames = trig_dur;
        dec->last_active_nb = 0;
        dec->last_worst_token_lp = trig_worst;
        if (out_score)
            *out_score = best_trig_score;
    } else {
        dec->last_best_score = best_score;
        dec->last_best_id = best_id;
        dec->last_dur_frames = best_dur;
        dec->last_active_nb = 0;
        dec->last_worst_token_lp = best_worst;
        if (out_score)
            *out_score = best_score;
    }
    dec->frame_idx++;
    if (triggered_id >= 0) {
        dec->cooldown_until = dec->frame_idx + dec->cfg.cooldown_frames;
        for (int k = 0; k < dec->num_keywords; ++k) {
            reset_kw_dp(&dec->keywords[k], dec->cfg.decode_mode);
        }
    }
    return triggered_id;
}

int xz_wake_decoder_step(xz_wake_decoder_t* dec, const float* log_probs, int vocab_size,
                         float* out_score) {
    if (!dec || !log_probs || vocab_size <= 1)
        return -1;
    if (dec->cfg.decode_mode == XZ_WAKE_DECODE_PEAK_STAY) {
        return step_peak_stay(dec, log_probs, vocab_size, out_score);
    }
    return step_multi_head(dec, log_probs, vocab_size, out_score);
}
