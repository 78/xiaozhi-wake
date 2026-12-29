#ifndef XZ_WASM_STRING_H_
#define XZ_WASM_STRING_H_

#include <stddef.h>

void* memcpy(void* dst, const void* src, size_t n);
void* memmove(void* dst, const void* src, size_t n);
void* memset(void* dst, int c, size_t n);
char* strncpy(char* dst, const char* src, size_t n);
int strncmp(const char* a, const char* b, size_t n);

#endif
