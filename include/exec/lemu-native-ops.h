/*
 * LEMU Hardware-Native SIMD, Crypto & Fast-Page Cache Library (lemu-native-ops.h)
 *
 * Maps Guest 128-bit SIMD (NEON <-> SSE2/AVX2), AES (ARMv8 <-> AES-NI),
 * CRC32C (ARMv8 CRC32 <-> SSE4.2), and 1-entry Last-Page TLB Cache directly
 * onto host hardware instructions when compiled with -O3 -march=native/-mcpu=native.
 *
 * Copyright (c) 2026 LEMU Project
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#ifndef EXEC_LEMU_NATIVE_OPS_H
#define EXEC_LEMU_NATIVE_OPS_H

#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "exec/lemu-native.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif
#endif

/*
 * 1-entry per-invocation Last-Page TLB Cache:
 * Eliminates repeated SoftMMU tlb_vaddr_to_host() calls when a native block
 * or coalesced loop reads/writes sequentially within the same 4KB Guest page.
 */
typedef struct LemuFastPageCache {
    uint64_t r_page;
    uint8_t *r_host;
    uint64_t w_page;
    uint8_t *w_host;
} LemuFastPageCache;

static inline void *lemu_fast_ram_ptr(LemuNativeCpuView *cpu,
                                      LemuFastPageCache *cache,
                                      uint64_t addr,
                                      uint32_t size,
                                      bool is_write)
{
    uint64_t off = addr & 0xfffULL;
    if (size == 0 || (off + (uint64_t)size) > 4096ULL) {
        return NULL;
    }
    uint64_t page = addr & ~0xfffULL;
    if (!is_write) {
        if (cache->r_host && cache->r_page == page) {
            return cache->r_host + off;
        }
        uint8_t *hp = (uint8_t *)cpu->ram_ptr(cpu->env, page, 4096, false);
        if (!hp) {
            return cpu->ram_ptr(cpu->env, addr, size, false);
        }
        cache->r_page = page;
        cache->r_host = hp;
        return hp + off;
    } else {
        if (cache->w_host && cache->w_page == page) {
            return cache->w_host + off;
        }
        uint8_t *hp = (uint8_t *)cpu->ram_ptr(cpu->env, page, 4096, true);
        if (!hp) {
            return cpu->ram_ptr(cpu->env, addr, size, true);
        }
        cache->w_page = page;
        cache->w_host = hp;
        return hp + off;
    }
}

static inline void lemu_v128_xor(uint8_t *dst, const uint8_t *a, const uint8_t *b)
{
#if defined(__SSE2__)
    __m128i va = _mm_loadu_si128((const __m128i *)a);
    __m128i vb = _mm_loadu_si128((const __m128i *)b);
    _mm_storeu_si128((__m128i *)dst, _mm_xor_si128(va, vb));
#elif defined(__ARM_NEON)
    vst1q_u8(dst, veorq_u8(vld1q_u8(a), vld1q_u8(b)));
#else
    for (int i = 0; i < 16; i++) dst[i] = a[i] ^ b[i];
#endif
}

static inline void lemu_v128_and(uint8_t *dst, const uint8_t *a, const uint8_t *b)
{
#if defined(__SSE2__)
    __m128i va = _mm_loadu_si128((const __m128i *)a);
    __m128i vb = _mm_loadu_si128((const __m128i *)b);
    _mm_storeu_si128((__m128i *)dst, _mm_and_si128(va, vb));
#elif defined(__ARM_NEON)
    vst1q_u8(dst, vandq_u8(vld1q_u8(a), vld1q_u8(b)));
#else
    for (int i = 0; i < 16; i++) dst[i] = a[i] & b[i];
#endif
}

static inline void lemu_v128_or(uint8_t *dst, const uint8_t *a, const uint8_t *b)
{
#if defined(__SSE2__)
    __m128i va = _mm_loadu_si128((const __m128i *)a);
    __m128i vb = _mm_loadu_si128((const __m128i *)b);
    _mm_storeu_si128((__m128i *)dst, _mm_or_si128(va, vb));
#elif defined(__ARM_NEON)
    vst1q_u8(dst, vorrq_u8(vld1q_u8(a), vld1q_u8(b)));
#else
    for (int i = 0; i < 16; i++) dst[i] = a[i] | b[i];
#endif
}

static inline void lemu_v128_add_i32(uint8_t *dst, const uint8_t *a, const uint8_t *b)
{
#if defined(__SSE2__)
    __m128i va = _mm_loadu_si128((const __m128i *)a);
    __m128i vb = _mm_loadu_si128((const __m128i *)b);
    _mm_storeu_si128((__m128i *)dst, _mm_add_epi32(va, vb));
#elif defined(__ARM_NEON)
    vst1q_u32((uint32_t *)dst, vaddq_u32(vld1q_u32((const uint32_t *)a),
                                         vld1q_u32((const uint32_t *)b)));
#else
    uint32_t ua[4], ub[4], ud[4];
    memcpy(ua, a, 16); memcpy(ub, b, 16);
    for (int i = 0; i < 4; i++) ud[i] = ua[i] + ub[i];
    memcpy(dst, ud, 16);
#endif
}

static inline void lemu_v128_sub_i32(uint8_t *dst, const uint8_t *a, const uint8_t *b)
{
#if defined(__SSE2__)
    __m128i va = _mm_loadu_si128((const __m128i *)a);
    __m128i vb = _mm_loadu_si128((const __m128i *)b);
    _mm_storeu_si128((__m128i *)dst, _mm_sub_epi32(va, vb));
#elif defined(__ARM_NEON)
    vst1q_u32((uint32_t *)dst, vsubq_u32(vld1q_u32((const uint32_t *)a),
                                         vld1q_u32((const uint32_t *)b)));
#else
    uint32_t ua[4], ub[4], ud[4];
    memcpy(ua, a, 16); memcpy(ub, b, 16);
    for (int i = 0; i < 4; i++) ud[i] = ua[i] - ub[i];
    memcpy(dst, ud, 16);
#endif
}

/*
 * Hardware CRC32C (Castagnoli polynomial 0x82F63B78):
 * Maps ARMv8 CRC32CX <-> x86_64 SSE4.2 CRC32 r64, r64.
 */
static inline uint32_t lemu_crc32c_u64(uint32_t crc, uint64_t val)
{
#if defined(__SSE4_2__)
    return (uint32_t)_mm_crc32_u64((uint64_t)crc, val);
#elif defined(__ARM_FEATURE_CRC32)
    return __crc32cd(crc, val);
#else
    crc ^= (uint32_t)val;
    for (int i = 0; i < 32; i++) {
        crc = (crc & 1U) ? ((crc >> 1) ^ 0x82f63b78U) : (crc >> 1);
    }
    crc ^= (uint32_t)(val >> 32);
    for (int i = 0; i < 32; i++) {
        crc = (crc & 1U) ? ((crc >> 1) ^ 0x82f63b78U) : (crc >> 1);
    }
    return crc;
#endif
}

#if !defined(__AES__) && !defined(__ARM_FEATURE_CRYPTO)
static const uint8_t LEMU_AES_SBOX[256] = {
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16
};
static inline uint8_t lemu_xtime(uint8_t x)
{
    return (uint8_t)((x << 1) ^ ((x & 0x80) ? 0x1b : 0));
}
#endif

static inline void lemu_aes_enc_round(uint8_t *state, const uint8_t *rkey)
{
#if defined(__AES__)
    __m128i s = _mm_loadu_si128((const __m128i *)state);
    __m128i k = _mm_loadu_si128((const __m128i *)rkey);
    _mm_storeu_si128((__m128i *)state, _mm_aesenc_si128(s, k));
#elif defined(__ARM_FEATURE_CRYPTO)
    uint8x16_t zero = vdupq_n_u8(0);
    uint8x16_t s = vld1q_u8(state);
    uint8x16_t k = vld1q_u8(rkey);
    s = vaesmcq_u8(vaeseq_u8(s, zero));
    vst1q_u8(state, veorq_u8(s, k));
#else
    uint8_t t[16];
    static const uint8_t sr[16] = {0,5,10,15, 4,9,14,3, 8,13,2,7, 12,1,6,11};
    for (int i = 0; i < 16; i++) t[i] = LEMU_AES_SBOX[state[sr[i]]];
    for (int c = 0; c < 4; c++) {
        uint8_t a0 = t[4*c+0], a1 = t[4*c+1], a2 = t[4*c+2], a3 = t[4*c+3];
        uint8_t h = a0 ^ a1 ^ a2 ^ a3;
        state[4*c+0] = a0 ^ h ^ lemu_xtime(a0 ^ a1) ^ rkey[4*c+0];
        state[4*c+1] = a1 ^ h ^ lemu_xtime(a1 ^ a2) ^ rkey[4*c+1];
        state[4*c+2] = a2 ^ h ^ lemu_xtime(a2 ^ a3) ^ rkey[4*c+2];
        state[4*c+3] = a3 ^ h ^ lemu_xtime(a3 ^ a0) ^ rkey[4*c+3];
    }
#endif
}

static inline void lemu_arm64_aese_aesmc(uint8_t *state, const uint8_t *key)
{
#if defined(__AES__)
    __m128i s = _mm_xor_si128(_mm_loadu_si128((const __m128i *)state),
                              _mm_loadu_si128((const __m128i *)key));
    _mm_storeu_si128((__m128i *)state, _mm_aesenc_si128(s, _mm_setzero_si128()));
#elif defined(__ARM_FEATURE_CRYPTO)
    uint8x16_t s = vld1q_u8(state);
    uint8x16_t k = vld1q_u8(key);
    vst1q_u8(state, vaesmcq_u8(vaeseq_u8(s, k)));
#else
    uint8_t xored[16];
    uint8_t zero[16] = {0};
    for (int i = 0; i < 16; i++) xored[i] = state[i] ^ key[i];
    lemu_aes_enc_round(xored, zero);
    memcpy(state, xored, 16);
#endif
}


/*
 * 128-bit Vector FP32 (4x float32):
 * Maps NEON FADD.4S / FMUL.4S / FMLA.4S <-> x86_64 SSE / FMA.
 */
static inline void lemu_v128_fadd_f32(uint8_t *dst, const uint8_t *a, const uint8_t *b)
{
#if defined(__SSE__)
    __m128 va = _mm_loadu_ps((const float *)a);
    __m128 vb = _mm_loadu_ps((const float *)b);
    _mm_storeu_ps((float *)dst, _mm_add_ps(va, vb));
#elif defined(__ARM_NEON)
    vst1q_f32((float *)dst, vaddq_f32(vld1q_f32((const float *)a), vld1q_f32((const float *)b)));
#else
    float fa[4], fb[4], fd[4];
    memcpy(fa, a, 16); memcpy(fb, b, 16);
    for (int i = 0; i < 4; i++) fd[i] = fa[i] + fb[i];
    memcpy(dst, fd, 16);
#endif
}

static inline void lemu_v128_fmul_f32(uint8_t *dst, const uint8_t *a, const uint8_t *b)
{
#if defined(__SSE__)
    __m128 va = _mm_loadu_ps((const float *)a);
    __m128 vb = _mm_loadu_ps((const float *)b);
    _mm_storeu_ps((float *)dst, _mm_mul_ps(va, vb));
#elif defined(__ARM_NEON)
    vst1q_f32((float *)dst, vmulq_f32(vld1q_f32((const float *)a), vld1q_f32((const float *)b)));
#else
    float fa[4], fb[4], fd[4];
    memcpy(fa, a, 16); memcpy(fb, b, 16);
    for (int i = 0; i < 4; i++) fd[i] = fa[i] * fb[i];
    memcpy(dst, fd, 16);
#endif
}

static inline void lemu_v128_fmla_f32(uint8_t *acc, const uint8_t *a, const uint8_t *b)
{
#if defined(__FMA__)
    __m128 vc = _mm_loadu_ps((const float *)acc);
    __m128 va = _mm_loadu_ps((const float *)a);
    __m128 vb = _mm_loadu_ps((const float *)b);
    _mm_storeu_ps((float *)acc, _mm_fmadd_ps(va, vb, vc));
#elif defined(__SSE__)
    __m128 vc = _mm_loadu_ps((const float *)acc);
    __m128 va = _mm_loadu_ps((const float *)a);
    __m128 vb = _mm_loadu_ps((const float *)b);
    _mm_storeu_ps((float *)acc, _mm_add_ps(vc, _mm_mul_ps(va, vb)));
#elif defined(__ARM_NEON)
    vst1q_f32((float *)acc, vfmaq_f32(vld1q_f32((const float *)acc),
                                      vld1q_f32((const float *)a),
                                      vld1q_f32((const float *)b)));
#else
    float fc[4], fa[4], fb[4];
    memcpy(fc, acc, 16); memcpy(fa, a, 16); memcpy(fb, b, 16);
    for (int i = 0; i < 4; i++) fc[i] += fa[i] * fb[i];
    memcpy(acc, fc, 16);
#endif
}


/*
 * Exact x86_64 EFLAGS computation helpers (CF=0x01, PF=0x04, AF=0x10, ZF=0x40, SF=0x80, OF=0x800).
 * Used by Tier-2 x86_64 native-ized blocks to write back CC_OP_EFLAGS (cc_op = 0, cc_src = flags).
 */
static inline uint64_t lemu_x86_pf(uint8_t low8)
{
    uint32_t x = low8;
    x ^= x >> 4;
    x ^= x >> 2;
    x ^= x >> 1;
    return ((x & 1U) == 0U) ? 0x04ULL : 0ULL;
}

static inline uint64_t lemu_x86_flags_logic64(uint64_t res)
{
    uint64_t f = lemu_x86_pf((uint8_t)res);
    if (res == 0) f |= 0x40ULL;        /* ZF */
    if (res >> 63) f |= 0x80ULL;       /* SF */
    return f;
}

static inline uint64_t lemu_x86_flags_add64(uint64_t a, uint64_t b, uint64_t res)
{
    uint64_t f = lemu_x86_flags_logic64(res);
    if (res < a) f |= 0x01ULL;         /* CF */
    if (((a ^ b ^ res) & 0x10ULL) != 0) f |= 0x10ULL; /* AF */
    if ((((~(a ^ b)) & (a ^ res)) >> 63) != 0) f |= 0x800ULL; /* OF */
    return f;
}

static inline uint64_t lemu_x86_flags_sub64(uint64_t a, uint64_t b, uint64_t res)
{
    uint64_t f = lemu_x86_flags_logic64(res);
    if (a < b) f |= 0x01ULL;           /* CF */
    if (((a ^ b ^ res) & 0x10ULL) != 0) f |= 0x10ULL; /* AF */
    if ((((a ^ b) & (a ^ res)) >> 63) != 0) f |= 0x800ULL; /* OF */
    return f;
}

static inline uint64_t lemu_rol64(uint64_t v, unsigned s)
{
    s &= 63U;
    return s ? ((v << s) | (v >> (64U - s))) : v;
}

static inline uint64_t lemu_ror64(uint64_t v, unsigned s)
{
    s &= 63U;
    return s ? ((v >> s) | (v << (64U - s))) : v;
}

#endif /* EXEC_LEMU_NATIVE_OPS_H */
