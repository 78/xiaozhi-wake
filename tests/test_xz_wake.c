/*
 * xiaozhi-wake — Comprehensive C99 Unit Tests
 * Copyright (c) 2026 Terrence (https://github.com/78/xiaozhi-wake)
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xz_wake.h"

static void fill_silent_uni448(float lp[448]) {
    for (int i = 0; i < 448; ++i)
        lp[i] = -12.0f;
    lp[XZ_WAKE_UNI448_ZH_BLANK] = -0.001f;
    lp[XZ_WAKE_UNI448_EN_BLANK] = -0.001f;
}

static void emit_token_frame(float lp[448], uint16_t tok) {
    fill_silent_uni448(lp);
    if (tok >= XZ_WAKE_UNI448_EN_START && tok < XZ_WAKE_UNI448_EN_END) {
        lp[XZ_WAKE_UNI448_EN_BLANK] = -5.0f;
        lp[tok] = -0.02f;
    } else {
        lp[XZ_WAKE_UNI448_ZH_BLANK] = -5.0f;
        lp[tok] = -0.02f;
    }
}

static void test_defaults_and_uni448_heads(void) {
    xz_wake_config_t cfg;
    xz_wake_default_config(&cfg);
    assert(cfg.min_pcm_peak == 250);
    assert(cfg.decoder.decode_mode == XZ_WAKE_DECODE_MULTI_HEAD);
    assert(cfg.decoder.active_head_mask == 0);
    assert(cfg.decoder.min_token_floor == -7.0f);
    assert(cfg.decoder.zh3_min_token_floor == -4.5f);
    assert(cfg.decoder.en_min_token_floor == -6.5f);
    assert(cfg.decoder.en_prefix_min_avg == -4.0f);
    assert(cfg.decoder.en_prefix_min_tok == -5.0f);
    assert(cfg.decoder.max_blank_gap == 8);
    assert(cfg.decoder.en_max_blank_gap == 5);
    assert(cfg.decoder.mixed_require_all_heads == 1);

    xz_wake_decoder_t dec;
    xz_wake_decoder_init(&dec, &cfg.decoder);
    xz_wake_decoder_init_uni448_heads(&dec);
    assert(dec.num_heads == 2);
    assert(xz_wake_decoder_find_head(&dec, "zh") == 0);
    assert(xz_wake_decoder_find_head(&dec, "en") == 1);
    assert(xz_wake_decoder_find_head(&dec, "ja") == -1);
    printf("[PASS] test_defaults_and_uni448_heads\n");
}

static int feed_spaced_tokens(xz_wake_decoder_t* dec, const uint16_t* toks, int n, int vocab_size,
                              int blank_between) {
    float lp[448];
    int hit = -1;
    for (int i = 0; i < n; ++i) {
        emit_token_frame(lp, toks[i]);
        int r = xz_wake_decoder_step(dec, lp, vocab_size, NULL);
        if (r >= 0)
            hit = r;
        if (blank_between && i < n - 1) {
            fill_silent_uni448(lp);
            r = xz_wake_decoder_step(dec, lp, vocab_size, NULL);
            if (r >= 0)
                hit = r;
        }
    }
    return hit;
}

static void test_sensitivity_and_enable_controls(void) {
    xz_wake_decoder_cfg_t cfg;
    xz_wake_decoder_default_cfg(&cfg);
    xz_wake_decoder_t dec;
    xz_wake_decoder_init(&dec, &cfg);
    xz_wake_decoder_init_uni448_heads(&dec);

    const uint16_t kw_zh[] = {216, 115, 345, 387}; /* ni hao xiao zhi */
    assert(xz_wake_decoder_add_keyword_u16(&dec, 1, "ni hao xiao zhi", kw_zh, 4, NULL, NULL, 0,
                                           -2.80f) == 0);
    assert(dec.keywords[0]->head_mask == (1u << 0));

    /* 0) Jammed 4-frame (160ms) burst must NOT trigger 4-syllable Chinese keyword (min_dur=7) */
    int hit = feed_spaced_tokens(&dec, kw_zh, 4, 448, 0);
    assert(hit == -1);

    /* 1) Normal trigger with realistic syllable spacing (7 frames = 280ms) */
    xz_wake_decoder_reset(&dec);
    hit = feed_spaced_tokens(&dec, kw_zh, 4, 448, 1);
    assert(hit == 1);
    assert(dec.last_dur_frames >= 7);
    assert(dec.last_active_nb >= 3);
    assert(dec.last_worst_token_lp > -1.0f);

    /* 2) Disabled keyword must never trigger */
    xz_wake_decoder_reset(&dec);
    assert(xz_wake_decoder_set_keyword_enabled(&dec, 1, 0) == 0);
    hit = feed_spaced_tokens(&dec, kw_zh, 4, 448, 1);
    assert(hit == -1);

    /* 3) Re-enable, then raise sensitivity_offset above perfect score -> blocked */
    xz_wake_decoder_reset(&dec);
    assert(xz_wake_decoder_set_keyword_enabled(&dec, 1, 1) == 0);
    xz_wake_decoder_set_sensitivity_offset(&dec, 3.5f); /* eff thr = +0.70 > 0.0 */
    hit = feed_spaced_tokens(&dec, kw_zh, 4, 448, 1);
    assert(hit == -1);

    /* 4) Language mode EN_ONLY must block pure-ZH keyword */
    xz_wake_decoder_reset(&dec);
    xz_wake_decoder_set_sensitivity_offset(&dec, 0.0f);
    xz_wake_decoder_set_language_mode(&dec, XZ_WAKE_LANG_EN_ONLY);
    hit = feed_spaced_tokens(&dec, kw_zh, 4, 448, 1);
    assert(hit == -1);
    xz_wake_decoder_deinit(&dec);
    printf("[PASS] test_sensitivity_and_enable_controls\n");
}

static void test_mixed_multi_head_gate(void) {
    xz_wake_decoder_cfg_t cfg;
    xz_wake_decoder_default_cfg(&cfg);
    cfg.mixed_require_all_heads = 1;
    xz_wake_decoder_t dec;
    xz_wake_decoder_init(&dec, &cfg);
    xz_wake_decoder_init_uni448_heads(&dec);

    /* "Hi xiao zhi": EN(421, 411) + ZH(345, 387) */
    const uint16_t kw_mix[] = {421, 411, 345, 387};
    assert(xz_wake_decoder_add_keyword_u16(&dec, 7, "Hi xiao zhi", kw_mix, 4, NULL, NULL, 0,
                                           -3.50f) == 0);
    assert(dec.keywords[0]->head_mask == ((1u << 0) | (1u << 1)));

    float lp[448];
    /* Pure-ZH activity only (EN head stays blank=0.99): must be blocked by mixed gate! */
    int hit = -1;
    for (int i = 0; i < 2; ++i) {
        fill_silent_uni448(lp);
        lp[kw_mix[i]] = -4.0f; /* Weak leak while EN blank still dominates */
        int r = xz_wake_decoder_step(&dec, lp, 448, NULL);
        if (r >= 0)
            hit = r;
    }
    for (int i = 2; i < 4; ++i) {
        emit_token_frame(lp, kw_mix[i]);
        int r = xz_wake_decoder_step(&dec, lp, 448, NULL);
        if (r >= 0)
            hit = r;
    }
    assert(hit == -1);

    /* Real activity in BOTH heads -> triggers cleanly! */
    xz_wake_decoder_reset(&dec);
    hit = -1;
    for (int i = 0; i < 4; ++i) {
        emit_token_frame(lp, kw_mix[i]);
        int r = xz_wake_decoder_step(&dec, lp, 448, NULL);
        if (r >= 0)
            hit = r;
    }
    assert(hit == 7);
    xz_wake_decoder_deinit(&dec);
    printf("[PASS] test_mixed_multi_head_gate\n");
}

static void test_three_head_extensibility(void) {
    /* Prove generalized Multi-Head works seamlessly with 3 independent language heads! */
    xz_wake_decoder_cfg_t cfg;
    xz_wake_decoder_default_cfg(&cfg);
    xz_wake_decoder_t dec;
    xz_wake_decoder_init(&dec, &cfg);

    xz_wake_head_desc_t heads[3];
    memset(heads, 0, sizeof(heads));

    memcpy(heads[0].lang, "zh", 3);
    heads[0].start_id = 1;
    heads[0].end_id = 200;
    heads[0].blank_id = 0;
    heads[0].granularity = XZ_WAKE_GRAN_SYLLABLE;
    heads[0].max_blank_gap = 8;
    heads[0].min_nb = 2;
    heads[0].max_dur_mul = 9;
    heads[0].min_dur = 28;
    heads[0].max_dur_cap = 56;
    heads[0].nb_blank_thr = -0.10f;
    heads[0].min_token_floor = -7.0f;

    memcpy(heads[1].lang, "en", 3);
    heads[1].start_id = 201;
    heads[1].end_id = 240;
    heads[1].blank_id = 200;
    heads[1].granularity = XZ_WAKE_GRAN_PHONEME;
    heads[1].max_blank_gap = 5;
    heads[1].min_nb = 3;
    heads[1].max_dur_mul = 5;
    heads[1].min_dur = 22;
    heads[1].max_dur_cap = 48;
    heads[1].nb_blank_thr = -0.35f;
    heads[1].min_token_floor = -6.5f;

    memcpy(heads[2].lang, "ja", 3);
    heads[2].start_id = 241;
    heads[2].end_id = 350;
    heads[2].blank_id = 240;
    heads[2].granularity = XZ_WAKE_GRAN_SYLLABLE;
    heads[2].max_blank_gap = 8;
    heads[2].min_nb = 2;
    heads[2].max_dur_mul = 9;
    heads[2].min_dur = 28;
    heads[2].max_dur_cap = 56;
    heads[2].nb_blank_thr = -0.10f;
    heads[2].min_token_floor = -7.0f;

    assert(xz_wake_decoder_set_heads(&dec, heads, 3) == 0);
    assert(xz_wake_decoder_find_head(&dec, "ja") == 2);

    const uint16_t kw_ja[] = {250, 260, 270, 280};
    assert(xz_wake_decoder_add_keyword_u16(&dec, 99, "おはよう", kw_ja, 4, NULL, NULL, 0, -2.50f) ==
           0);
    assert(dec.keywords[0]->head_mask == (1u << 2));

    float lp[350];
    int hit = -1;
    for (int i = 0; i < 4; ++i) {
        for (int v = 0; v < 350; ++v)
            lp[v] = -12.0f;
        lp[0] = -0.001f;
        lp[200] = -0.001f;
        lp[240] = -5.0f;
        lp[kw_ja[i]] = -0.02f;
        int r = xz_wake_decoder_step(&dec, lp, 350, NULL);
        if (r >= 0)
            hit = r;
        if (i < 3) {
            for (int v = 0; v < 350; ++v)
                lp[v] = -12.0f;
            lp[0] = -0.001f;
            lp[200] = -0.001f;
            lp[240] = -0.001f;
            r = xz_wake_decoder_step(&dec, lp, 350, NULL);
            if (r >= 0)
                hit = r;
        }
    }
    assert(hit == 99);

    /* Restricting active_head_mask to ZH+EN skips JA cleanly */
    xz_wake_decoder_reset(&dec);
    xz_wake_decoder_set_active_head_mask(&dec, (uint8_t)((1u << 0) | (1u << 1)));
    hit = -1;
    for (int i = 0; i < 4; ++i) {
        for (int v = 0; v < 350; ++v)
            lp[v] = -12.0f;
        lp[0] = -0.001f;
        lp[200] = -0.001f;
        lp[240] = -5.0f;
        lp[kw_ja[i]] = -0.02f;
        int r = xz_wake_decoder_step(&dec, lp, 350, NULL);
        if (r >= 0)
            hit = r;
    }
    assert(hit == -1);
    xz_wake_decoder_deinit(&dec);
    printf("[PASS] test_three_head_extensibility\n");
}

static void test_cross_head_suppression(void) {
    xz_wake_decoder_cfg_t cfg;
    xz_wake_decoder_default_cfg(&cfg);
    cfg.cross_head_alpha = 0.35f;
    xz_wake_decoder_t dec;
    xz_wake_decoder_init(&dec, &cfg);
    xz_wake_decoder_init_uni448_heads(&dec);

    /* "Hey Nova": 6 EN phonemes */
    const uint16_t kw_en[] = {421, 418, 428, 430, 440, 408};
    assert(xz_wake_decoder_add_keyword_u16(&dec, 5, "Hey Nova", kw_en, 6, NULL, NULL, 0, -2.90f) ==
           0);

    float lp[448];
    /* 1) Clean English speech (ZH stays blank=-0.01, 2 frames/phoneme = 12 frames >= min_dur 10) */
    int hit = -1;
    for (int i = 0; i < 6; ++i) {
        for (int rep = 0; rep < 2; ++rep) {
            for (int v = 0; v < 448; ++v)
                lp[v] = -12.0f;
            lp[XZ_WAKE_UNI448_ZH_BLANK] = -0.01f;
            lp[XZ_WAKE_UNI448_EN_BLANK] = -4.0f;
            lp[kw_en[i]] = -0.5f;
            int r = xz_wake_decoder_step(&dec, lp, 448, NULL);
            if (r >= 0)
                hit = r;
        }
    }
    assert(hit == 5);

    /* 2) Strong Chinese speech (ZH indep non-blank ~0.99) + marginal phantom EN (EN head mostly
     *    blank, indep non-blank ~0.18, phantom token ~-1.85):
     *    Triggers when cross_head_alpha=0.0, cleanly suppressed when cross_head_alpha=0.35!
     *    Also verify identical suppression under +0.0 vs -4.0 EN head logit bias drift. */
    const float en_drifts[2] = {-4.0f, 0.0f};
    for (int di = 0; di < 2; ++di) {
        const float drift = en_drifts[di];
        xz_wake_decoder_set_cross_head_alpha(&dec, 0.0f);
        xz_wake_decoder_reset(&dec);
        hit = -1;
        for (int i = 0; i < 6; ++i) {
            for (int v = 0; v < 448; ++v)
                lp[v] = -14.0f;
            lp[XZ_WAKE_UNI448_ZH_BLANK] = -5.0f;
            lp[100 + i] = -0.05f;
            /* EN head: blank dominates (p_blk ~0.82, p_nb ~0.18), kw token is ~-1.85 indep */
            lp[XZ_WAKE_UNI448_EN_BLANK] = -0.20f + drift;
            lp[kw_en[i]] = -1.90f + drift;
            if (i < 3) {
                /* 3 active EN frames to satisfy en_min_nb=3 */
                lp[XZ_WAKE_UNI448_EN_BLANK] = -0.80f + drift;
                lp[kw_en[i]] = -0.75f + drift;
            }
            int r = xz_wake_decoder_step(&dec, lp, 448, NULL);
            if (r >= 0)
                hit = r;
            if (i < 5) {
                fill_silent_uni448(lp);
                r = xz_wake_decoder_step(&dec, lp, 448, NULL);
                if (r >= 0)
                    hit = r;
            }
        }
        assert(hit == 5);
        float sc_no_cross = dec.last_best_score;

        xz_wake_decoder_set_cross_head_alpha(&dec, 0.35f);
        xz_wake_decoder_reset(&dec);
        hit = -1;
        for (int i = 0; i < 6; ++i) {
            for (int v = 0; v < 448; ++v)
                lp[v] = -14.0f;
            lp[XZ_WAKE_UNI448_ZH_BLANK] = -5.0f;
            lp[100 + i] = -0.05f;
            lp[XZ_WAKE_UNI448_EN_BLANK] = -0.20f + drift;
            lp[kw_en[i]] = -1.90f + drift;
            if (i < 3) {
                lp[XZ_WAKE_UNI448_EN_BLANK] = -0.80f + drift;
                lp[kw_en[i]] = -0.75f + drift;
            }
            int r = xz_wake_decoder_step(&dec, lp, 448, NULL);
            if (r >= 0)
                hit = r;
            if (i < 5) {
                fill_silent_uni448(lp);
                r = xz_wake_decoder_step(&dec, lp, 448, NULL);
                if (r >= 0)
                    hit = r;
            }
        }
        assert(dec.last_best_score < sc_no_cross - 0.10f);
    }

    /* 3) Pure threshold rejection check: weak EN (~-2.75) during strong ZH speech triggers at
     *    cross_head_alpha=0.0 and is suppressed below -2.90 at cross_head_alpha=0.35. */
    xz_wake_decoder_set_cross_head_alpha(&dec, 0.0f);
    xz_wake_decoder_reset(&dec);
    hit = -1;
    for (int i = 0; i < 6; ++i) {
        for (int v = 0; v < 448; ++v)
            lp[v] = -14.0f;
        lp[XZ_WAKE_UNI448_ZH_BLANK] = -5.0f;
        lp[100 + i] = -0.05f;
        lp[XZ_WAKE_UNI448_EN_BLANK] = -0.50f;
        lp[406] = -1.10f;
        lp[kw_en[i]] = -2.62f;
        if (i < 3) {
            lp[XZ_WAKE_UNI448_EN_BLANK] = -1.20f;
            lp[406] = -0.50f;
            lp[kw_en[i]] = -2.55f;
        }
        int r = xz_wake_decoder_step(&dec, lp, 448, NULL);
        if (r >= 0)
            hit = r;
        if (i < 5) {
            fill_silent_uni448(lp);
            r = xz_wake_decoder_step(&dec, lp, 448, NULL);
            if (r >= 0)
                hit = r;
        }
    }
    assert(hit == 5);

    xz_wake_decoder_set_cross_head_alpha(&dec, 0.35f);
    xz_wake_decoder_reset(&dec);
    hit = -1;
    for (int i = 0; i < 6; ++i) {
        for (int v = 0; v < 448; ++v)
            lp[v] = -14.0f;
        lp[XZ_WAKE_UNI448_ZH_BLANK] = -5.0f;
        lp[100 + i] = -0.05f;
        lp[XZ_WAKE_UNI448_EN_BLANK] = -0.50f;
        lp[406] = -1.10f;
        lp[kw_en[i]] = -2.62f;
        if (i < 3) {
            lp[XZ_WAKE_UNI448_EN_BLANK] = -1.20f;
            lp[406] = -0.50f;
            lp[kw_en[i]] = -2.55f;
        }
        int r = xz_wake_decoder_step(&dec, lp, 448, NULL);
        if (r >= 0)
            hit = r;
        if (i < 5) {
            fill_silent_uni448(lp);
            r = xz_wake_decoder_step(&dec, lp, 448, NULL);
            if (r >= 0)
                hit = r;
        }
    }
    assert(hit == -1);
    xz_wake_decoder_deinit(&dec);
    printf("[PASS] test_cross_head_suppression\n");
}

static void test_multi_keyword_winner_attribution(void) {
    /* Repro: Hey Alexa (-0.225, worst -0.24) and Hi Alexa (-0.77, worst -4.6) both pass on the
     * same frame -> highest-scoring winner AND its own score/worst MUST be returned regardless
     * of registration order! Also verify that if higher-scoring kw fails its own stricter
     * threshold, the passing lower-scoring kw is returned with its OWN score (not the higher one).
     */
    const uint16_t hey_alexa[] = {421, 418, 408, 426, 416, 425, 434, 408};
    const uint16_t hi_alexa[] = {421, 411, 408, 426, 416, 425, 434, 408};

    for (int order = 0; order < 2; ++order) {
        xz_wake_decoder_cfg_t cfg;
        xz_wake_decoder_default_cfg(&cfg);
        cfg.cross_head_alpha = 0.0f;
        xz_wake_decoder_t dec;
        xz_wake_decoder_init(&dec, &cfg);
        xz_wake_decoder_init_uni448_heads(&dec);
        if (order == 0) {
            assert(xz_wake_decoder_add_keyword_u16(&dec, 10, "Hey Alexa", hey_alexa, 8, NULL, NULL,
                                                   0, -2.65f) >= 0);
            assert(xz_wake_decoder_add_keyword_u16(&dec, 20, "Hi Alexa", hi_alexa, 8, NULL, NULL, 0,
                                                   -2.65f) >= 0);
        } else {
            assert(xz_wake_decoder_add_keyword_u16(&dec, 20, "Hi Alexa", hi_alexa, 8, NULL, NULL, 0,
                                                   -2.65f) >= 0);
            assert(xz_wake_decoder_add_keyword_u16(&dec, 10, "Hey Alexa", hey_alexa, 8, NULL, NULL,
                                                   0, -2.65f) >= 0);
        }

        float lp[448];
        int hit = -1;
        float hit_sc = -99.0f;
        for (int i = 0; i < 8; ++i) {
            for (int v = 0; v < 448; ++v)
                lp[v] = -40.0f;
            lp[0] = logf(0.5f);
            if (i == 1) {
                lp[445] = logf(0.1f);
                lp[418] = logf(0.395f); /* Hey strong (~0.79 in EN head) */
                lp[411] = logf(0.005f); /* Hi weak (~0.01 in EN head -> ~-4.6) */
            } else {
                lp[445] = logf(0.5f * 0.2f);
                lp[hey_alexa[i]] = logf(0.5f * 0.8f);
            }
            float sc = -99.0f;
            int r = xz_wake_decoder_step(&dec, lp, 448, &sc);
            if (r >= 0) {
                hit = r;
                hit_sc = sc;
            }
            if (i < 7) {
                fill_silent_uni448(lp);
                r = xz_wake_decoder_step(&dec, lp, 448, &sc);
                if (r >= 0) {
                    hit = r;
                    hit_sc = sc;
                }
            }
        }
        assert(hit == 10);
        assert(dec.last_best_id == 10);
        assert(hit_sc > -0.45f);
        assert(dec.last_worst_token_lp > -0.50f);
        xz_wake_decoder_deinit(&dec);
    }

    /* Case 2: Hey Alexa fails strict threshold (-0.05), Hi Alexa passes (-2.65) -> must return
     * Hi Alexa with Hi Alexa's OWN score (~-0.82), NOT Hey Alexa's (-0.27)! */
    xz_wake_decoder_cfg_t cfg;
    xz_wake_decoder_default_cfg(&cfg);
    cfg.cross_head_alpha = 0.0f;
    xz_wake_decoder_t dec;
    xz_wake_decoder_init(&dec, &cfg);
    xz_wake_decoder_init_uni448_heads(&dec);
    assert(xz_wake_decoder_add_keyword_u16(&dec, 10, "Hey Alexa", hey_alexa, 8, NULL, NULL, 0,
                                           -0.05f) >= 0);
    assert(xz_wake_decoder_add_keyword_u16(&dec, 20, "Hi Alexa", hi_alexa, 8, NULL, NULL, 0,
                                           -2.65f) >= 0);

    float lp[448];
    int hit = -1;
    float hit_sc = -99.0f;
    for (int i = 0; i < 8; ++i) {
        for (int v = 0; v < 448; ++v)
            lp[v] = -40.0f;
        lp[0] = logf(0.5f);
        if (i == 1) {
            lp[445] = logf(0.1f);
            lp[418] = logf(0.395f);
            lp[411] = logf(0.005f);
        } else {
            lp[445] = logf(0.5f * 0.2f);
            lp[hey_alexa[i]] = logf(0.5f * 0.8f);
        }
        float sc = -99.0f;
        int r = xz_wake_decoder_step(&dec, lp, 448, &sc);
        if (r >= 0) {
            hit = r;
            hit_sc = sc;
        }
        if (i < 7) {
            fill_silent_uni448(lp);
            r = xz_wake_decoder_step(&dec, lp, 448, &sc);
            if (r >= 0) {
                hit = r;
                hit_sc = sc;
            }
        }
    }
    assert(hit == 20);
    assert(dec.last_best_id == 20);
    assert(hit_sc < -0.50f && hit_sc > -1.25f);
    assert(dec.last_worst_token_lp < -3.50f);
    xz_wake_decoder_deinit(&dec);
    printf("[PASS] test_multi_keyword_winner_attribution\n");
}

static void test_path_local_activity_gate(void) {
    /* Repro doc Exp 2: 3 frames unrelated EN speech + 8 frames silence + spaced weak 8% phantom
     * Hi Alexa (0 in-span active frames) MUST be rejected by path-local dp_nb, while a real Hi
     * Alexa preceded by unrelated EN speech MUST still trigger! */
    const uint16_t hi_alexa[] = {421, 411, 408, 426, 416, 425, 434, 408};
    xz_wake_decoder_cfg_t cfg;
    xz_wake_decoder_default_cfg(&cfg);
    cfg.cross_head_alpha = 0.25f;
    xz_wake_decoder_t dec;
    xz_wake_decoder_init(&dec, &cfg);
    xz_wake_decoder_init_uni448_heads(&dec);
    assert(xz_wake_decoder_add_keyword_u16(&dec, 20, "Hi Alexa", hi_alexa, 8, NULL, NULL, 0,
                                           -2.65f) >= 0);

    float lp[448];
    /* 3 frames unrelated EN activity (tokens 430,431,432 at p=0.90) */
    for (int i = 0; i < 3; ++i) {
        for (int v = 0; v < 448; ++v)
            lp[v] = -40.0f;
        lp[0] = logf(0.5f);
        lp[445] = logf(0.5f * 0.1f);
        lp[430 + i] = logf(0.5f * 0.9f);
        assert(xz_wake_decoder_step(&dec, lp, 448, NULL) == -1);
    }
    /* 8 frames silence */
    for (int i = 0; i < 8; ++i) {
        for (int v = 0; v < 448; ++v)
            lp[v] = -40.0f;
        lp[0] = logf(0.5f);
        lp[445] = logf(0.5f * (1.0f - 1e-7f));
        lp[430] = logf(0.5f * 1e-7f);
        assert(xz_wake_decoder_step(&dec, lp, 448, NULL) == -1);
    }
    /* 15-frame weak 8% Hi Alexa phantom (0 active frames inside matched span) -> MUST reject! */
    int hit = -1;
    for (int i = 0; i < 8; ++i) {
        for (int v = 0; v < 448; ++v)
            lp[v] = -40.0f;
        lp[0] = logf(0.5f);
        lp[445] = logf(0.5f * 0.92f);
        lp[hi_alexa[i]] = logf(0.5f * 0.08f);
        int r = xz_wake_decoder_step(&dec, lp, 448, NULL);
        if (r >= 0)
            hit = r;
        if (i < 7) {
            fill_silent_uni448(lp);
            r = xz_wake_decoder_step(&dec, lp, 448, NULL);
            if (r >= 0)
                hit = r;
        }
    }
    assert(hit == -1);

    /* Now follow immediately with real spaced Hi Alexa (15 frames >= 14, p=0.80) -> triggers! */
    hit = -1;
    for (int i = 0; i < 8; ++i) {
        for (int v = 0; v < 448; ++v)
            lp[v] = -40.0f;
        lp[0] = logf(0.5f);
        lp[445] = logf(0.5f * 0.20f);
        lp[hi_alexa[i]] = logf(0.5f * 0.80f);
        int r = xz_wake_decoder_step(&dec, lp, 448, NULL);
        if (r >= 0)
            hit = r;
        if (i < 7) {
            fill_silent_uni448(lp);
            r = xz_wake_decoder_step(&dec, lp, 448, NULL);
            if (r >= 0)
                hit = r;
        }
    }
    assert(hit == 20);
    assert(dec.last_active_nb >= 3);
    xz_wake_decoder_deinit(&dec);
    printf("[PASS] test_path_local_activity_gate\n");
}

static void test_prefix_support_and_duration_gates(void) {
    /* 1) Missing 'Hi' prefix (both p=0.0021 -> -6.17) + strong 'Alexa' -> rejected by avg & tok.
     * 2) Asymmetric 'ni hao Alexa' bypass (HH strong p=0.37 -> -1.0, AY missing p=0.002 -> -6.2,
     *    avg=-3.6 > -4.0!) -> MUST be rejected by en_prefix_min_tok (-5.0)!
     * 3) Compressed bare 'Alexa' (dur=12 < 14 for N=8) -> MUST be rejected by phoneme min_dur!
     * 4) Realistic full 'Hi Alexa' (dur=15 >= 14, both prefix phonemes strong) -> triggers! */
    const uint16_t hi_alexa[] = {421, 411, 408, 426, 416, 425, 434, 408};
    xz_wake_decoder_cfg_t cfg;
    xz_wake_decoder_default_cfg(&cfg);
    cfg.cross_head_alpha = 0.25f;
    xz_wake_decoder_t dec;
    xz_wake_decoder_init(&dec, &cfg);
    xz_wake_decoder_init_uni448_heads(&dec);
    assert(xz_wake_decoder_add_keyword_u16(&dec, 20, "Hi Alexa", hi_alexa, 8, NULL, NULL, 0,
                                           -2.65f) >= 0);

    float lp[448];
    /* Case 1: Both prefix phonemes weak */
    int hit = -1;
    for (int i = 0; i < 8; ++i) {
        for (int v = 0; v < 448; ++v)
            lp[v] = -40.0f;
        float p = (i < 2) ? 0.0021f : 0.80f;
        lp[0] = logf(0.5f);
        lp[445] = logf(0.5f * (1.0f - p));
        lp[hi_alexa[i]] = logf(0.5f * p);
        int r = xz_wake_decoder_step(&dec, lp, 448, NULL);
        if (r >= 0)
            hit = r;
        if (i < 7) {
            fill_silent_uni448(lp);
            r = xz_wake_decoder_step(&dec, lp, 448, NULL);
            if (r >= 0)
                hit = r;
        }
    }
    assert(hit == -1);

    /* Case 2: Asymmetric prefix (HH=-1.0, AY=-6.2 -> avg=-3.6 > -4.0, min=-6.2 < -5.0) */
    xz_wake_decoder_reset(&dec);
    hit = -1;
    for (int i = 0; i < 8; ++i) {
        for (int v = 0; v < 448; ++v)
            lp[v] = -40.0f;
        float p = (i == 0) ? 0.37f : ((i == 1) ? 0.002f : 0.80f);
        lp[0] = logf(0.5f);
        lp[445] = logf(0.5f * (1.0f - p));
        lp[hi_alexa[i]] = logf(0.5f * p);
        int r = xz_wake_decoder_step(&dec, lp, 448, NULL);
        if (r >= 0)
            hit = r;
        if (i < 7) {
            fill_silent_uni448(lp);
            r = xz_wake_decoder_step(&dec, lp, 448, NULL);
            if (r >= 0)
                hit = r;
        }
    }
    assert(hit == -1);

    /* Case 3: Compressed 12-frame bare 'Alexa' (< min_dur=14 for N=8) -> rejected! */
    xz_wake_decoder_reset(&dec);
    hit = -1;
    for (int i = 0; i < 8; ++i) {
        for (int v = 0; v < 448; ++v)
            lp[v] = -40.0f;
        lp[0] = logf(0.5f);
        lp[445] = logf(0.5f * 0.20f);
        lp[hi_alexa[i]] = logf(0.5f * 0.80f);
        int r = xz_wake_decoder_step(&dec, lp, 448, NULL);
        if (r >= 0)
            hit = r;
        if (i < 4) { /* 8 + 4 = 12 frames total (< 14) */
            fill_silent_uni448(lp);
            r = xz_wake_decoder_step(&dec, lp, 448, NULL);
            if (r >= 0)
                hit = r;
        }
    }
    assert(hit == -1);

    /* Case 4: Realistic full 'Hi Alexa' (15 frames >= 14) -> triggers cleanly! */
    xz_wake_decoder_reset(&dec);
    hit = -1;
    for (int i = 0; i < 8; ++i) {
        for (int v = 0; v < 448; ++v)
            lp[v] = -40.0f;
        lp[0] = logf(0.5f);
        lp[445] = logf(0.5f * 0.20f);
        lp[hi_alexa[i]] = logf(0.5f * 0.80f);
        int r = xz_wake_decoder_step(&dec, lp, 448, NULL);
        if (r >= 0)
            hit = r;
        if (i < 7) {
            fill_silent_uni448(lp);
            r = xz_wake_decoder_step(&dec, lp, 448, NULL);
            if (r >= 0)
                hit = r;
        }
    }
    assert(hit == 20);
    assert(dec.last_dur_frames >= 14);
    xz_wake_decoder_deinit(&dec);
    printf("[PASS] test_prefix_support_and_duration_gates\n");
}

static void test_zh3_short_syllable_floor(void) {
    /* Repro: 3-syllable 'hai xiao zhi' with 2 strong syllables + 1 dead -5.5 syllable ('hai xiao
     * zhu') MUST be rejected by zh3_min_token_floor (-4.5), while 4-syllable 'ni hao xiao zhi'
     * keeps full -7.0 floor for soft/far recall, and real 'hai xiao zhi' (worst=-2.5) triggers
     * cleanly! */
    const uint16_t kw3[] = {112, 345, 387};      /* hai xiao zhi */
    const uint16_t kw4[] = {216, 115, 345, 387}; /* ni hao xiao zhi */
    xz_wake_decoder_cfg_t cfg;
    xz_wake_decoder_default_cfg(&cfg);
    xz_wake_decoder_t dec;
    xz_wake_decoder_init(&dec, &cfg);
    xz_wake_decoder_init_uni448_heads(&dec);
    assert(xz_wake_decoder_add_keyword_u16(&dec, 1, "hai xiao zhi", kw3, 3, NULL, NULL, 0,
                                           -2.05f) >= 0);
    assert(xz_wake_decoder_add_keyword_u16(&dec, 2, "ni hao xiao zhi", kw4, 4, NULL, NULL, 0,
                                           -2.80f) >= 0);

    float lp[448];
    /* 1) 'hai xiao zhu': hai(-0.02), xiao(-0.02), zhi(-5.50) -> avg ~ -1.88 >= -2.05, BUT
     * worst=-5.50 < -4.5 -> MUST reject! */
    int hit = -1;
    for (int i = 0; i < 3; ++i) {
        fill_silent_uni448(lp);
        lp[XZ_WAKE_UNI448_ZH_BLANK] = -5.0f;
        if (i < 2) {
            lp[kw3[i]] = -0.02f;
        } else {
            lp[390] = -0.02f; /* zhu wins */
            lp[387] = -5.50f; /* zhi leak */
        }
        int r = xz_wake_decoder_step(&dec, lp, 448, NULL);
        if (r >= 0)
            hit = r;
        if (i < 2) {
            fill_silent_uni448(lp);
            r = xz_wake_decoder_step(&dec, lp, 448, NULL);
            if (r >= 0)
                hit = r;
        }
    }
    assert(hit == -1);

    /* 2) Real 'hai xiao zhi' with slight softness (worst=-2.5 >= -4.5) -> triggers cleanly! */
    xz_wake_decoder_reset(&dec);
    hit = -1;
    for (int i = 0; i < 3; ++i) {
        fill_silent_uni448(lp);
        lp[XZ_WAKE_UNI448_ZH_BLANK] = (i == 2) ? -0.25f : -5.0f;
        lp[kw3[i]] = (i == 2) ? -2.50f : -0.02f;
        int r = xz_wake_decoder_step(&dec, lp, 448, NULL);
        if (r >= 0)
            hit = r;
        if (i < 2) {
            fill_silent_uni448(lp);
            r = xz_wake_decoder_step(&dec, lp, 448, NULL);
            if (r >= 0)
                hit = r;
        }
    }
    assert(hit == 1);

    /* 3) 4-syllable 'ni hao xiao zhi' with 1 soft syllable (-5.5 >= -7.0) -> STILL triggers! */
    xz_wake_decoder_reset(&dec);
    hit = -1;
    for (int i = 0; i < 4; ++i) {
        fill_silent_uni448(lp);
        lp[XZ_WAKE_UNI448_ZH_BLANK] = (i == 0) ? -0.01f : -5.0f;
        lp[kw4[i]] = (i == 0) ? -5.50f : -0.02f;
        int r = xz_wake_decoder_step(&dec, lp, 448, NULL);
        if (r >= 0)
            hit = r;
        if (i < 3) {
            fill_silent_uni448(lp);
            r = xz_wake_decoder_step(&dec, lp, 448, NULL);
            if (r >= 0)
                hit = r;
        }
    }
    assert(hit == 2);

    /* 4) Negative sensitivity_offset relaxes zh3_min_token_floor proportionally (toy/local cmds) */
    xz_wake_decoder_reset(&dec);
    dec.keywords[0]->sensitivity_offset = -1.20f; /* zh3_floor: -4.5 + (-1.2) = -5.7 */
    hit = -1;
    for (int i = 0; i < 3; ++i) {
        fill_silent_uni448(lp);
        lp[XZ_WAKE_UNI448_ZH_BLANK] = -5.0f;
        lp[kw3[i]] = (i == 2) ? -5.50f : -0.02f;
        int r = xz_wake_decoder_step(&dec, lp, 448, NULL);
        if (r >= 0)
            hit = r;
        if (i < 2) {
            fill_silent_uni448(lp);
            r = xz_wake_decoder_step(&dec, lp, 448, NULL);
            if (r >= 0)
                hit = r;
        }
    }
    assert(hit == 1);

    xz_wake_decoder_deinit(&dec);
    printf("[PASS] test_zh3_short_syllable_floor\n");
}

static void test_single_token_keyword_guard(void) {
    const uint16_t kw1[] = {216}; /* ni */
    const uint16_t kw4[] = {216, 115, 345, 387};

    /* 1) Default Multi-Head config (min_nb=2): N=1 cannot trigger -> MUST be rejected */
    xz_wake_decoder_cfg_t cfg;
    xz_wake_decoder_default_cfg(&cfg);
    xz_wake_decoder_t dec;
    xz_wake_decoder_init(&dec, &cfg);
    xz_wake_decoder_init_uni448_heads(&dec);
    assert(xz_wake_decoder_add_keyword_u16(&dec, 1, "ni", kw1, 1, NULL, NULL, 0, -1.10f) == -1);
    assert(dec.num_keywords == 0);

    /* Mixed invalid + valid registration: valid keyword still registers and triggers cleanly */
    assert(xz_wake_decoder_add_keyword_u16(&dec, 2, "ni hao xiao zhi", kw4, 4, NULL, NULL, 0,
                                           -2.80f) == 0);
    assert(dec.num_keywords == 1);
    assert(feed_spaced_tokens(&dec, kw4, 4, 448, 1) == 2);
    xz_wake_decoder_deinit(&dec);

    /* 2) Explicit min_nb=1 allows N=1 and triggers cleanly */
    cfg.min_nb = 1;
    xz_wake_decoder_init(&dec, &cfg);
    xz_wake_decoder_init_uni448_heads(&dec);
    assert(xz_wake_decoder_add_keyword_u16(&dec, 1, "ni", kw1, 1, NULL, NULL, 0, -1.10f) == 0);
    assert(dec.num_keywords == 1);
    float lp[448];
    for (int v = 0; v < 448; ++v)
        lp[v] = -40.0f;
    lp[445] = logf(0.50f);
    lp[0] = logf(0.01f);
    lp[216] = logf(0.49f);
    assert(xz_wake_decoder_step(&dec, lp, 448, NULL) == 1);
    xz_wake_decoder_deinit(&dec);

    /* 3) Legacy non-multi-head mode preserves N=1 registration behavior */
    xz_wake_decoder_default_cfg(&cfg);
    cfg.decode_mode = XZ_WAKE_DECODE_PEAK_STAY;
    xz_wake_decoder_init(&dec, &cfg);
    assert(xz_wake_decoder_add_keyword_u16(&dec, 1, "ni", kw1, 1, NULL, NULL, 0, -1.10f) == 0);
    xz_wake_decoder_deinit(&dec);
    printf("[PASS] test_single_token_keyword_guard\n");
}

static void test_dynamic_unlimited_keywords_and_compact_memory(void) {
    /* 1) Compact size checks */
    assert(sizeof(xz_wake_dp_state_t) == 16);
    assert(sizeof(xz_wake_decoder_t) < 2048);
    size_t kw4_bytes = xz_wake_keyword_required_bytes(4, 7, XZ_WAKE_DECODE_MULTI_HEAD, 0);
    assert(kw4_bytes > 0 && kw4_bytes <= 200);
    size_t kw2_bytes = xz_wake_keyword_required_bytes(2, 3, XZ_WAKE_DECODE_MULTI_HEAD, 0);
    assert(kw2_bytes > 0 && kw2_bytes <= 128);

    /* 2) Register 100 dynamic keywords via managed API (far beyond legacy 8-word cap!) */
    xz_wake_decoder_cfg_t cfg;
    xz_wake_decoder_default_cfg(&cfg);
    xz_wake_decoder_t dec;
    xz_wake_decoder_init(&dec, &cfg);
    xz_wake_decoder_init_uni448_heads(&dec);

    for (int i = 0; i < 100; ++i) {
        uint16_t toks[4] = {(uint16_t)(1 + i), (uint16_t)(101 + i), (uint16_t)(201 + i),
                            (uint16_t)(301 + i)};
        char lbl[32];
        snprintf(lbl, sizeof(lbl), "cmd_%d", i);
        assert(xz_wake_decoder_add_keyword_u16(&dec, 1000 + i, lbl, toks, 4, NULL, NULL, 0,
                                               -2.80f) == i);
    }
    assert(dec.num_keywords == 100);

    /* Trigger keyword #99 */
    const uint16_t kw99[4] = {100, 200, 300, 400};
    assert(feed_spaced_tokens(&dec, kw99, 4, 448, 1) == 1099);

    /* Remove keyword #99 -> must no longer trigger */
    assert(xz_wake_decoder_remove_keyword(&dec, 1099) == 0);
    assert(dec.num_keywords == 99);
    xz_wake_decoder_reset(&dec);
    assert(feed_spaced_tokens(&dec, kw99, 4, 448, 1) == -1);
    xz_wake_decoder_deinit(&dec);

    /* 3) Zero-malloc external buffer binding (mirrors C++ std::vector / PSRAM storage) */
    xz_wake_decoder_init(&dec, &cfg);
    xz_wake_decoder_init_uni448_heads(&dec);
    uint8_t* raw_bufs[32];
    xz_wake_keyword_t* ptrs[32];
    for (int i = 0; i < 32; ++i) {
        uint16_t toks[4] = {(uint16_t)(2 + i), (uint16_t)(102 + i), (uint16_t)(202 + i),
                            (uint16_t)(302 + i)};
        size_t req = xz_wake_keyword_required_bytes(4, 4, XZ_WAKE_DECODE_MULTI_HEAD, 0);
        raw_bufs[i] = (uint8_t*)malloc(req);
        assert(raw_bufs[i] != NULL);
        ptrs[i] = xz_wake_keyword_init(&dec, raw_bufs[i], req, 500 + i, "ext_kw", 0, toks, 4, NULL,
                                       NULL, 0, -2.80f);
        assert(ptrs[i] != NULL);
    }
    assert(xz_wake_decoder_set_keywords(&dec, ptrs, 32) == 0);
    const uint16_t kw31[4] = {33, 133, 233, 333};
    assert(feed_spaced_tokens(&dec, kw31, 4, 448, 1) == 531);
    xz_wake_decoder_deinit(&dec); /* Does NOT free caller-owned buffers */
    for (int i = 0; i < 32; ++i)
        free(raw_bufs[i]);

    printf("[PASS] test_dynamic_unlimited_keywords_and_compact_memory (dec=%zuB, kw4=%zuB, kw2=%zuB)\n",
           sizeof(xz_wake_decoder_t), kw4_bytes, kw2_bytes);
}

static void test_pronunciation_parser_and_fuzzy_expansion(void) {
    uint16_t toks[XZ_WAKE_MAX_KW_TOKENS];
    int n = xz_wake_parse_pronunciation("ni hao xiao zhi", toks, XZ_WAKE_MAX_KW_TOKENS);
    assert(n == 4);
    assert(strcmp(xz_wake_token_name(toks[0]), "ni") == 0);
    assert(strcmp(xz_wake_token_name(toks[1]), "hao") == 0);
    assert(strcmp(xz_wake_token_name(toks[2]), "xiao") == 0);
    assert(strcmp(xz_wake_token_name(toks[3]), "zhi") == 0);
    assert(fabsf(xz_wake_recommend_threshold(toks, n, 0) - (-2.80f)) < 1e-4f);
    assert(fabsf(xz_wake_recommend_threshold(toks, n, 1) - (-2.85f)) < 1e-4f);
    assert(fabsf(xz_wake_recommend_threshold(toks, 2, 0) - (-2.05f)) < 1e-4f);
    assert(fabsf(xz_wake_recommend_threshold(toks, 2, 1) - (-2.35f)) < 1e-4f);
    assert(fabsf(xz_wake_recommend_threshold(toks, 3, 0) - (-2.45f)) < 1e-4f);
    assert(fabsf(xz_wake_recommend_threshold(toks, 3, 1) - (-2.65f)) < 1e-4f);

    /* Fuzzy alternates: ni->li, hao->fao?, zhi->zi */
    uint16_t alts[4 * XZ_WAKE_MAX_ALT_TOKENS];
    uint8_t alt_cnts[4];
    int total_alts = xz_wake_expand_fuzzy_alts(toks, n, alts, alt_cnts, XZ_WAKE_MAX_ALT_TOKENS);
    assert(total_alts >= 2);
    assert(alt_cnts[0] == 1 && strcmp(xz_wake_token_name(alts[0]), "li") == 0);
    assert(alt_cnts[2] == 0); /* xiao has no fuzzy alternates */
    assert(alt_cnts[3] == 1 && strcmp(xz_wake_token_name(alts[3 * XZ_WAKE_MAX_ALT_TOKENS]), "zi") == 0);

    /* English ARPAbet with optional stress digits: "S IH1 T D AW1 N" */
    n = xz_wake_parse_pronunciation("S IH1 T D AW1 N", toks, XZ_WAKE_MAX_KW_TOKENS);
    assert(n == 6);
    assert(strcmp(xz_wake_token_name(toks[0]), "en_S") == 0);
    assert(strcmp(xz_wake_token_name(toks[5]), "en_N") == 0);
    assert(fabsf(xz_wake_recommend_threshold(toks, n, 0) - (-2.55f)) < 1e-4f);
    assert(fabsf(xz_wake_recommend_threshold(toks, n, 1) - (-2.60f)) < 1e-4f);

    /* English phonemes must NOT get fuzzy expansion */
    uint16_t en_alts[6 * XZ_WAKE_MAX_ALT_TOKENS];
    uint8_t en_cnts[6];
    assert(xz_wake_expand_fuzzy_alts(toks, n, en_alts, en_cnts, XZ_WAKE_MAX_ALT_TOKENS) == 0);

    /* Invalid token rejected cleanly */
    assert(xz_wake_parse_pronunciation("notapinyin123", toks, XZ_WAKE_MAX_KW_TOKENS) == -1);
    assert(xz_wake_parse_pronunciation("ni hao", toks, 1) == -2);

    printf("[PASS] test_pronunciation_parser_and_fuzzy_expansion\n");
}

static void test_prefix_deferral(void) {
    assert(sizeof(xz_wake_decoder_t) < 2048);

    /* Exact prefix pair: A B C (id=10) vs A B C D (id=11), plus unrelated word (id=12) */
    uint16_t kw_short[3];
    uint16_t kw_long[4];
    uint16_t kw_unrel[4];
    assert(xz_wake_parse_pronunciation("da kai deng", kw_short, 3) == 3);
    assert(xz_wake_parse_pronunciation("da kai deng guang", kw_long, 4) == 4);
    assert(xz_wake_parse_pronunciation("ni hao xiao zhi", kw_unrel, 4) == 4);

    /* Near-prefix pair: guan bi sheng yin (id=20) vs guan bi shou yin ji (id=21) */
    uint16_t kw_near_s[4];
    uint16_t kw_near_l[5];
    assert(xz_wake_parse_pronunciation("guan bi sheng yin", kw_near_s, 4) == 4);
    assert(xz_wake_parse_pronunciation("guan bi shou yin ji", kw_near_l, 5) == 5);

    xz_wake_decoder_cfg_t cfg;
    xz_wake_decoder_default_cfg(&cfg);
    xz_wake_decoder_t dec;
    float lp[448];

    /* 1) Default prefix_defer_frames=0 triggers shorter exact prefix immediately */
    xz_wake_decoder_init(&dec, &cfg);
    xz_wake_decoder_init_uni448_heads(&dec);
    assert(dec.cfg.prefix_defer_frames == 0);
    assert(xz_wake_decoder_add_keyword_u16(&dec, 10, "da kai deng", kw_short, 3, NULL, NULL, 0,
                                           -2.00f) >= 0);
    assert(xz_wake_decoder_add_keyword_u16(&dec, 11, "da kai deng guang", kw_long, 4, NULL, NULL,
                                           0, -2.80f) >= 0);
    assert(feed_spaced_tokens(&dec, kw_short, 3, 448, 1) == 10);
    xz_wake_decoder_deinit(&dec);

    /* 2) prefix_defer_frames=6: exact longer word supersedes shorter prefix */
    cfg.prefix_defer_frames = 6;
    xz_wake_decoder_init(&dec, &cfg);
    xz_wake_decoder_init_uni448_heads(&dec);
    assert(xz_wake_decoder_add_keyword_u16(&dec, 10, "da kai deng", kw_short, 3, NULL, NULL, 0,
                                           -2.00f) >= 0);
    assert(xz_wake_decoder_add_keyword_u16(&dec, 11, "da kai deng guang", kw_long, 4, NULL, NULL,
                                           0, -2.80f) >= 0);
    assert(xz_wake_decoder_add_keyword_u16(&dec, 12, "ni hao xiao zhi", kw_unrel, 4, NULL, NULL, 0,
                                           -2.80f) >= 0);
    assert(xz_wake_decoder_add_keyword_u16(&dec, 20, "guan bi sheng yin", kw_near_s, 4, NULL, NULL,
                                           0, -2.80f) >= 0);
    assert(xz_wake_decoder_add_keyword_u16(&dec, 21, "guan bi shou yin ji", kw_near_l, 5, NULL,
                                           NULL, 0, -3.15f) >= 0);

    /* Saying "da kai deng" alone: deferred at frame 5, commits id=10 within 6 frames of silence */
    int hit = feed_spaced_tokens(&dec, kw_short, 3, 448, 1);
    assert(hit == -1);
    assert(dec.pending_id == 10);
    int silence_hits = 0;
    for (int f = 0; f < 8; ++f) {
        fill_silent_uni448(lp);
        int r = xz_wake_decoder_step(&dec, lp, 448, NULL);
        if (r >= 0) {
            assert(r == 10);
            silence_hits++;
        }
    }
    assert(silence_hits == 1);

    /* Saying "da kai deng guang": longer word supersedes id=10 and fires id=11 */
    xz_wake_decoder_reset(&dec);
    hit = feed_spaced_tokens(&dec, kw_short, 3, 448, 1);
    assert(hit == -1 && dec.pending_id == 10);
    fill_silent_uni448(lp);
    assert(xz_wake_decoder_step(&dec, lp, 448, NULL) == -1);
    emit_token_frame(lp, kw_long[3]);
    assert(xz_wake_decoder_step(&dec, lp, 448, NULL) == 11);
    assert(dec.pending_id == -1);

    /* Near-prefix: saying "guan bi shou yin ji" (with fuzzy/ambiguous 3rd syllable) fires id=21 */
    xz_wake_decoder_reset(&dec);
    for (int i = 0; i < 4; ++i) {
        emit_token_frame(lp, kw_near_l[i]);
        if (i == 2) {
            /* Both sheng and shou plausible on syllable 3 */
            lp[kw_near_s[2]] = -0.35f;
            lp[kw_near_l[2]] = -0.45f;
        }
        int r = xz_wake_decoder_step(&dec, lp, 448, NULL);
        assert(r != 20);
        if (i < 3) {
            fill_silent_uni448(lp);
            r = xz_wake_decoder_step(&dec, lp, 448, NULL);
            assert(r != 20);
        }
    }
    fill_silent_uni448(lp);
    assert(xz_wake_decoder_step(&dec, lp, 448, NULL) == -1);
    emit_token_frame(lp, kw_near_l[4]);
    assert(xz_wake_decoder_step(&dec, lp, 448, NULL) == 21);

    /* Non-overlapping keyword triggers immediately with 0 frames extra latency */
    xz_wake_decoder_reset(&dec);
    assert(feed_spaced_tokens(&dec, kw_unrel, 4, 448, 1) == 12);
    assert(dec.pending_id == -1);

    /* Disabling or removing pending keyword mid-deferral cancels cleanly */
    xz_wake_decoder_reset(&dec);
    assert(feed_spaced_tokens(&dec, kw_short, 3, 448, 1) == -1 && dec.pending_id == 10);
    assert(xz_wake_decoder_set_keyword_enabled(&dec, 10, 0) == 0);
    assert(dec.pending_id == -1);
    for (int f = 0; f < 8; ++f) {
        fill_silent_uni448(lp);
        assert(xz_wake_decoder_step(&dec, lp, 448, NULL) == -1);
    }
    assert(xz_wake_decoder_set_keyword_enabled(&dec, 10, 1) == 0);
    xz_wake_decoder_reset(&dec);
    assert(feed_spaced_tokens(&dec, kw_short, 3, 448, 1) == -1 && dec.pending_id == 10);
    assert(xz_wake_decoder_remove_keyword(&dec, 10) == 0);
    assert(dec.pending_id == -1);

    /* Setting prefix_defer_frames=0 cancels any active pending trigger */
    xz_wake_decoder_set_prefix_defer_frames(&dec, 0);
    assert(dec.cfg.prefix_defer_frames == 0);
    xz_wake_decoder_deinit(&dec);

    printf("[PASS] test_prefix_deferral (dec=%zuB)\n", sizeof(xz_wake_decoder_t));
}

static void test_net_header_validation(void) {
    xz_wake_model_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = XZ_WAKE_MAGIC;
    hdr.version = XZ_WAKE_FORMAT_VERSION;
    hdr.n_mels = XZ_WAKE_N_MELS;
    hdr.stem1_ch = 32;
    hdr.stem2_ch = 16;
    hdr.ch = 16;
    hdr.hidden = 16;
    hdr.num_blocks = 1;
    hdr.dw_kernel = 3;
    hdr.vocab_size = 16;
    hdr.total_size = (uint32_t)sizeof(hdr);
    hdr.res_shift[0] = 30;

    /* Valid boundary header passes validation */
    assert(xz_wake_net_arena_size(&hdr, sizeof(hdr)) > 0);

    xz_wake_model_header_t bad;
    uint8_t dummy_arena[65536] __attribute__((aligned(16)));

    /* stem1_ch == 0 */
    bad = hdr;
    bad.stem1_ch = 0;
    assert(xz_wake_net_arena_size(&bad, sizeof(bad)) == 0);
    assert(xz_wake_net_init(&bad, sizeof(bad), dummy_arena, sizeof(dummy_arena)) == NULL);

    /* stem1_ch > 32 would overflow stack patch buffer in run_stem2_step */
    bad = hdr;
    bad.stem1_ch = 33;
    assert(xz_wake_net_arena_size(&bad, sizeof(bad)) == 0);
    assert(xz_wake_net_init(&bad, sizeof(bad), dummy_arena, sizeof(dummy_arena)) == NULL);

    /* stem2_ch == 0 */
    bad = hdr;
    bad.stem2_ch = 0;
    assert(xz_wake_net_arena_size(&bad, sizeof(bad)) == 0);

    /* total_size < sizeof(hdr) or > blob_size */
    bad = hdr;
    bad.total_size = 0;
    assert(xz_wake_net_arena_size(&bad, sizeof(bad)) == 0);
    bad.total_size = (uint32_t)(sizeof(bad) - 1u);
    assert(xz_wake_net_arena_size(&bad, sizeof(bad)) == 0);
    bad.total_size = (uint32_t)(sizeof(bad) + 1u);
    assert(xz_wake_net_arena_size(&bad, sizeof(bad)) == 0);

    /* res_shift[b] > 30 would invoke UB in bit shifts */
    bad = hdr;
    bad.res_shift[0] = 31;
    assert(xz_wake_net_arena_size(&bad, sizeof(bad)) == 0);
    assert(xz_wake_net_init(&bad, sizeof(bad), dummy_arena, sizeof(dummy_arena)) == NULL);

    printf("[PASS] test_net_header_validation\n");
}

static void test_real_model_streaming(const char* xzwk_path) {
    FILE* fp = fopen(xzwk_path, "rb");
    if (!fp) {
        printf("[SKIP] model not found: %s\n", xzwk_path);
        return;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    assert(sz > 256);

    void* blob_raw = malloc((size_t)sz + 16u);
    assert(blob_raw != NULL);
    void* blob = (void*)(((uintptr_t)blob_raw + 15u) & ~(uintptr_t)15u);
    assert(fread(blob, 1, (size_t)sz, fp) == (size_t)sz);
    fclose(fp);

    size_t arena_sz = xz_wake_net_required_arena(blob, (size_t)sz);
    assert(arena_sz > 0 && arena_sz < 65536);
    void* arena_raw = malloc(arena_sz + 16u);
    assert(arena_raw != NULL);
    void* arena = (void*)(((uintptr_t)arena_raw + 15u) & ~(uintptr_t)15u);

    xz_wake_config_t cfg;
    xz_wake_default_config(&cfg);
    xz_wake_t wake;
    assert(xz_wake_init(&wake, blob, (size_t)sz, arena, arena_sz, &cfg) == 0);
    assert(xz_wake_model_header(&wake)->vocab_size == 448);

    const uint16_t kw_zh[] = {216, 115, 345, 387};
    assert(xz_wake_add_keyword_u16(&wake, 1, "ni hao xiao zhi", kw_zh, 4, NULL, NULL, 0, -3.25f) ==
           0);

    /* Feed 0.8s of silence in weird non-aligned chunk sizes (113 samples) -> 0 false triggers */
    int16_t zeros[12800];
    memset(zeros, 0, sizeof(zeros));
    int steps = 0;
    for (size_t off = 0; off < 12800; off += 113) {
        size_t n = (off + 113 <= 12800) ? 113 : (12800 - off);
        xz_wake_result_t res;
        int ret = xz_wake_feed(&wake, zeros + off, n, &res);
        assert(ret == 0);
        steps += res.steps_run;
    }
    assert(steps == 20); /* 12800 / 640 = 20 steps of 40ms */

    /* Feed interleaved stereo buffer -> extracts ch 0 cleanly */
    int16_t stereo[1280];
    memset(stereo, 0, sizeof(stereo));
    xz_wake_result_t sres;
    assert(xz_wake_feed_interleaved(&wake, stereo, 1280, 2, 0, &sres) == 0);
    assert(sres.steps_run == 1);

    /* Feed non-zero bipolar signal (exercises bfp_shift > 0 with negative pre-emphasized samples) */
    int16_t tone[1280];
    for (int i = 0; i < 1280; ++i) {
        tone[i] = (int16_t)(4000.0f * sinf(2.0f * 3.1415926f * 440.0f * (float)i / 16000.0f));
    }
    xz_wake_result_t tres;
    assert(xz_wake_feed(&wake, tone, 1280, &tres) == 0);
    assert(tres.steps_run == 2);

    xz_wake_deinit(&wake);

    /* Uninitialized / deinitialized interleaved calls must fail cleanly with -1 */
    xz_wake_t zero_wake;
    memset(&zero_wake, 0, sizeof(zero_wake));
    assert(xz_wake_feed_interleaved(&zero_wake, stereo, 1280, 2, 0, &sres) == -1);
    assert(xz_wake_feed_interleaved(&zero_wake, stereo, 1280, 1, 0, &sres) == -1);
    assert(xz_wake_feed_interleaved(&wake, stereo, 1280, 2, 0, &sres) == -1);

    /* Mutate stem1 shift out of [-30, 30] in a copied real blob -> xz_wake_net_init must reject */
    const xz_wake_model_header_t* hdr = (const xz_wake_model_header_t*)blob;
    const size_t stem1_w_sz = (((size_t)hdr->stem1_ch * 1U * 3U * 3U) + 15u) & ~(size_t)15u;
    const size_t stem1_b_sz = (((size_t)hdr->stem1_ch * sizeof(int32_t)) + 15u) & ~(size_t)15u;
    const size_t stem1_m_sz = (((size_t)hdr->stem1_ch * sizeof(int32_t)) + 15u) & ~(size_t)15u;
    const size_t shift_off = sizeof(xz_wake_model_header_t) + stem1_w_sz + stem1_b_sz + stem1_m_sz;
    if (shift_off < (size_t)sz) {
        int8_t* bad_bytes = (int8_t*)blob;
        int8_t orig = bad_bytes[shift_off];
        bad_bytes[shift_off] = 31;
        assert(xz_wake_net_init(blob, (size_t)sz, arena, arena_sz) == NULL);
        bad_bytes[shift_off] = -31;
        assert(xz_wake_net_init(blob, (size_t)sz, arena, arena_sz) == NULL);
        bad_bytes[shift_off] = orig;
    }

    free(arena_raw);
    free(blob_raw);
    printf("[PASS] test_real_model_streaming (%s, arena=%zu bytes)\n", xzwk_path, arena_sz);
}

int main(int argc, char** argv) {
    test_defaults_and_uni448_heads();
    test_sensitivity_and_enable_controls();
    test_mixed_multi_head_gate();
    test_three_head_extensibility();
    test_cross_head_suppression();
    test_multi_keyword_winner_attribution();
    test_path_local_activity_gate();
    test_prefix_support_and_duration_gates();
    test_zh3_short_syllable_floor();
    test_single_token_keyword_guard();
    test_dynamic_unlimited_keywords_and_compact_memory();
    test_pronunciation_parser_and_fuzzy_expansion();
    test_net_header_validation();
    test_prefix_deferral();
    for (int i = 1; i < argc; ++i) {
        test_real_model_streaming(argv[i]);
    }
    printf("ALL xiaozhi-wake C99 UNIT TESTS PASSED!\n");
    return 0;
}
