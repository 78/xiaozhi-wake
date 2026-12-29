#ifndef XZ_WASM_MATH_H_
#define XZ_WASM_MATH_H_

__attribute__((import_module("env"), import_name("expf"))) float expf(float x);
__attribute__((import_module("env"), import_name("logf"))) float logf(float x);

static inline float fabsf(float x) {
    return __builtin_fabsf(x);
}
static inline float sqrtf(float x) {
    return __builtin_sqrtf(x);
}

#endif
