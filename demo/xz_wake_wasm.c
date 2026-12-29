/*
 * xiaozhi-wake — Standalone Freestanding WebAssembly Wrapper
 *
 * Compiles the exact C99 ESP32 engine (../src/xz_wake*.c) into a ~25 KB zero-runtime
 * WebAssembly module with bit-exact parity to ESP32-S3 / ESP32-C3 hardware.
 *
 * Copyright (c) 2026 Terrence (https://github.com/78/xiaozhi-wake)
 * SPDX-License-Identifier: MIT
 */

#include <stddef.h>
#include <stdint.h>

#include "xz_wake.h"

#define WASM_EXPORT(name) __attribute__((export_name(name)))

/* ---------- Minimal freestanding string primitives (no libc runtime needed) ---------- */
__attribute__((noinline)) void* memcpy(void* dst, const void* src, size_t n) {
    uint8_t* d = (uint8_t*)dst;
    const uint8_t* s = (const uint8_t*)src;
    for (size_t i = 0; i < n; ++i) {
        d[i] = s[i];
    }
    return dst;
}

__attribute__((noinline)) void* memmove(void* dst, const void* src, size_t n) {
    uint8_t* d = (uint8_t*)dst;
    const uint8_t* s = (const uint8_t*)src;
    if (d < s) {
        for (size_t i = 0; i < n; ++i) {
            d[i] = s[i];
        }
    } else if (d > s) {
        for (size_t i = n; i > 0; --i) {
            d[i - 1] = s[i - 1];
        }
    }
    return dst;
}

__attribute__((noinline)) void* memset(void* dst, int c, size_t n) {
    uint8_t* d = (uint8_t*)dst;
    uint8_t v = (uint8_t)c;
    for (size_t i = 0; i < n; ++i) {
        d[i] = v;
    }
    return dst;
}

char* strncpy(char* dst, const char* src, size_t n) {
    size_t i = 0;
    for (; i < n && src[i] != '\0'; ++i) {
        dst[i] = src[i];
    }
    for (; i < n; ++i) {
        dst[i] = '\0';
    }
    return dst;
}

int strncmp(const char* a, const char* b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        unsigned char ca = (unsigned char)a[i];
        unsigned char cb = (unsigned char)b[i];
        if (ca != cb)
            return (int)ca - (int)cb;
        if (ca == '\0')
            return 0;
    }
    return 0;
}

/* ---------- Static 16-byte-aligned linear memory buffers ---------- */
#define WASM_HEAP_BYTES (2u * 1024u * 1024u)
#define WASM_KW_ARENA_BYTES (64u * 1024u)
#define WASM_PCM_CAP 16384

static uint8_t s_heap[WASM_HEAP_BYTES] __attribute__((aligned(16)));
static uint32_t s_heap_off = 0;

static uint8_t s_kw_arena[WASM_KW_ARENA_BYTES] __attribute__((aligned(16)));
static uint32_t s_kw_arena_off = 0;

static void* wasm_kw_alloc(size_t size, void* ctx) {
    (void)ctx;
    uint32_t aligned = (s_kw_arena_off + 7u) & ~7u;
    if (aligned + size > WASM_KW_ARENA_BYTES) {
        return NULL;
    }
    void* ptr = &s_kw_arena[aligned];
    s_kw_arena_off = (aligned + (uint32_t)size + 7u) & ~7u;
    return ptr;
}

static void wasm_kw_free(void* ptr, void* ctx) {
    (void)ptr;
    (void)ctx;
}

static int16_t s_pcm_buf[WASM_PCM_CAP] __attribute__((aligned(16)));
static uint16_t s_tok_buf[XZ_WAKE_MAX_KW_TOKENS];
static uint16_t s_alt_buf[XZ_WAKE_MAX_KW_TOKENS * XZ_WAKE_MAX_ALT_TOKENS];
static uint8_t s_alt_cnt[XZ_WAKE_MAX_KW_TOKENS];
static char s_lbl_buf[64];

static xz_wake_t s_wake;
static int s_initialized = 0;
static uint32_t s_arena_bytes = 0;
static xz_wake_result_t s_last_res;

WASM_EXPORT("wasm_heap_reset")
void wasm_heap_reset(void) {
    s_heap_off = 0;
    s_kw_arena_off = 0;
    s_initialized = 0;
    s_arena_bytes = 0;
}

WASM_EXPORT("wasm_alloc")
void* wasm_alloc(uint32_t size) {
    uint32_t aligned = (s_heap_off + 15u) & ~15u;
    if (aligned + size > WASM_HEAP_BYTES) {
        return NULL;
    }
    void* ptr = &s_heap[aligned];
    s_heap_off = (aligned + size + 15u) & ~15u;
    return ptr;
}

WASM_EXPORT("wasm_pcm_buf_ptr")
int16_t* wasm_pcm_buf_ptr(void) { return s_pcm_buf; }

WASM_EXPORT("wasm_pcm_buf_cap")
int32_t wasm_pcm_buf_cap(void) { return WASM_PCM_CAP; }

WASM_EXPORT("wasm_tok_buf_ptr")
uint16_t* wasm_tok_buf_ptr(void) { return s_tok_buf; }

WASM_EXPORT("wasm_alt_buf_ptr")
uint16_t* wasm_alt_buf_ptr(void) { return s_alt_buf; }

WASM_EXPORT("wasm_alt_cnt_ptr")
uint8_t* wasm_alt_cnt_ptr(void) { return s_alt_cnt; }

WASM_EXPORT("wasm_lbl_buf_ptr")
char* wasm_lbl_buf_ptr(void) { return s_lbl_buf; }

WASM_EXPORT("wasm_init")
int32_t wasm_init(const void* model_blob, uint32_t blob_size, int32_t min_pcm_peak, float sens_off,
                  float cross_alpha) {
    if (!model_blob || blob_size < sizeof(xz_wake_model_header_t)) {
        return -1;
    }
    size_t arena_sz = xz_wake_net_required_arena(model_blob, (size_t)blob_size);
    if (arena_sz == 0) {
        return -2;
    }
    void* arena = wasm_alloc((uint32_t)arena_sz);
    if (!arena) {
        return -3;
    }

    const xz_wake_model_header_t* hdr = (const xz_wake_model_header_t*)model_blob;
    const int is_tiny = (hdr->ch < 96);

    xz_wake_config_t cfg;
    xz_wake_default_config(&cfg);
    cfg.min_pcm_peak = (min_pcm_peak >= 0) ? min_pcm_peak : 250;
    cfg.decoder.sensitivity_offset = sens_off;
    cfg.decoder.en_min_token_floor = is_tiny ? -6.2f : -6.5f;
    cfg.decoder.cross_head_alpha = (cross_alpha >= 0.0f) ? cross_alpha : (is_tiny ? 0.35f : 0.30f);

    int rc = xz_wake_init(&s_wake, model_blob, (size_t)blob_size, arena, arena_sz, &cfg);
    if (rc != 0) {
        s_initialized = 0;
        return rc - 10;
    }
    s_kw_arena_off = 0;
    xz_wake_set_allocator(&s_wake, wasm_kw_alloc, wasm_kw_free, NULL);
    s_initialized = 1;
    s_arena_bytes = (uint32_t)arena_sz;
    memset(&s_last_res, 0, sizeof(s_last_res));
    return 0;
}

WASM_EXPORT("wasm_model_vocab")
int32_t wasm_model_vocab(void) {
    if (!s_initialized)
        return 0;
    const xz_wake_model_header_t* h = xz_wake_model_header(&s_wake);
    return h ? (int32_t)h->vocab_size : 0;
}

WASM_EXPORT("wasm_model_ch")
int32_t wasm_model_ch(void) {
    if (!s_initialized)
        return 0;
    const xz_wake_model_header_t* h = xz_wake_model_header(&s_wake);
    return h ? (int32_t)h->ch : 0;
}

WASM_EXPORT("wasm_model_hidden")
int32_t wasm_model_hidden(void) {
    if (!s_initialized)
        return 0;
    const xz_wake_model_header_t* h = xz_wake_model_header(&s_wake);
    return h ? (int32_t)h->hidden : 0;
}

WASM_EXPORT("wasm_model_blocks")
int32_t wasm_model_blocks(void) {
    if (!s_initialized)
        return 0;
    const xz_wake_model_header_t* h = xz_wake_model_header(&s_wake);
    return h ? (int32_t)h->num_blocks : 0;
}

WASM_EXPORT("wasm_model_arena_bytes")
uint32_t wasm_model_arena_bytes(void) { return s_arena_bytes; }

WASM_EXPORT("wasm_model_is_tiny")
int32_t wasm_model_is_tiny(void) {
    if (!s_initialized)
        return 0;
    const xz_wake_model_header_t* h = xz_wake_model_header(&s_wake);
    return (h && h->ch < 96) ? 1 : 0;
}

WASM_EXPORT("wasm_clear_keywords")
void wasm_clear_keywords(void) {
    if (s_initialized) {
        xz_wake_decoder_deinit(&s_wake.decoder);
        s_kw_arena_off = 0;
        xz_wake_set_allocator(&s_wake, wasm_kw_alloc, wasm_kw_free, NULL);
    }
}

WASM_EXPORT("wasm_add_keyword")
int32_t wasm_add_keyword(int32_t id, int32_t n_tokens, int32_t use_alts, float custom_threshold) {
    if (!s_initialized || n_tokens <= 0 || n_tokens > XZ_WAKE_MAX_KW_TOKENS) {
        return -1;
    }
    s_lbl_buf[sizeof(s_lbl_buf) - 1] = '\0';
    return xz_wake_add_keyword_u16(&s_wake, (int)id, s_lbl_buf, s_tok_buf, (int)n_tokens,
                                   use_alts ? s_alt_buf : NULL, use_alts ? s_alt_cnt : NULL,
                                   use_alts ? XZ_WAKE_MAX_ALT_TOKENS : 0, custom_threshold);
}

WASM_EXPORT("wasm_reset")
void wasm_reset(void) {
    if (s_initialized)
        xz_wake_reset(&s_wake);
}

WASM_EXPORT("wasm_set_sensitivity_offset")
void wasm_set_sensitivity_offset(float offset) {
    if (s_initialized)
        xz_wake_set_sensitivity_offset(&s_wake, offset);
}

WASM_EXPORT("wasm_set_cross_head_alpha")
void wasm_set_cross_head_alpha(float alpha) {
    if (s_initialized)
        xz_wake_set_cross_head_alpha(&s_wake, alpha);
}

WASM_EXPORT("wasm_set_min_pcm_peak")
void wasm_set_min_pcm_peak(int32_t peak) {
    if (s_initialized)
        xz_wake_set_min_pcm_peak(&s_wake, peak);
}

WASM_EXPORT("wasm_set_language_mode")
void wasm_set_language_mode(int32_t mode) {
    if (s_initialized)
        xz_wake_set_language_mode(&s_wake, (int)mode);
}

WASM_EXPORT("wasm_set_keyword_enabled")
int32_t wasm_set_keyword_enabled(int32_t id, int32_t enabled) {
    return s_initialized ? xz_wake_set_keyword_enabled(&s_wake, (int)id, (int)enabled) : -1;
}

WASM_EXPORT("wasm_set_keyword_threshold")
int32_t wasm_set_keyword_threshold(int32_t id, float thr) {
    return s_initialized ? xz_wake_set_keyword_threshold(&s_wake, (int)id, thr) : -1;
}

WASM_EXPORT("wasm_feed")
int32_t wasm_feed(int32_t num_samples) {
    if (!s_initialized || num_samples <= 0 || num_samples > WASM_PCM_CAP) {
        return -1;
    }
    return xz_wake_feed(&s_wake, s_pcm_buf, (size_t)num_samples, &s_last_res);
}

WASM_EXPORT("wasm_res_triggered")
int32_t wasm_res_triggered(void) { return s_last_res.triggered; }

WASM_EXPORT("wasm_res_suppressed_quiet")
int32_t wasm_res_suppressed_quiet(void) { return s_last_res.suppressed_quiet; }

WASM_EXPORT("wasm_res_keyword_id")
int32_t wasm_res_keyword_id(void) { return s_last_res.keyword_id; }

WASM_EXPORT("wasm_res_score")
float wasm_res_score(void) { return s_last_res.score; }

WASM_EXPORT("wasm_res_pcm_peak")
int32_t wasm_res_pcm_peak(void) { return s_last_res.pcm_peak; }

WASM_EXPORT("wasm_res_dur_frames")
int32_t wasm_res_dur_frames(void) { return s_last_res.dur_frames; }

WASM_EXPORT("wasm_res_active_nb")
int32_t wasm_res_active_nb(void) { return s_last_res.active_nb; }

WASM_EXPORT("wasm_res_worst_token_lp")
float wasm_res_worst_token_lp(void) { return s_last_res.worst_token_lp; }

WASM_EXPORT("wasm_res_steps_run")
int32_t wasm_res_steps_run(void) { return s_last_res.steps_run; }
