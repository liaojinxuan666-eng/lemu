/*
 * LEMU Tier-2 Native-ization Engine (lemu-native.h) — ABI v3
 *
 * Supports:
 *   - 64-bit Integer ALU, Branches & Coalesced Tight Loops (with interrupt exit check)
 *   - Safe Guest RAM Load/Store Fast-Path (SoftMMU TLB + 1-entry Last-Page Cache)
 *   - 128-bit SIMD (NEON <-> SSE2/AVX2), AES (ARMv8 <-> AES-NI), CRC32C & SHA-256
 *
 * Copyright (c) 2026 LEMU Project
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#ifndef EXEC_LEMU_NATIVE_H
#define EXEC_LEMU_NATIVE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define LEMU_NATIVE_ABI_VERSION  5
#define LEMU_NATIVE_SYMBOL_NAME  "lemu_native_module"

#define LEMU_NATIVE_FALLBACK     0
#define LEMU_NATIVE_HANDLED      1

typedef void *(*LemuRamPtrFn)(void *env, uint64_t vaddr,
                              uint32_t size, bool is_write);

typedef struct LemuNativeCpuView {
    uint64_t         *gprs;        /* AArch64: env->xregs[0..31], x86_64: env->regs[0..15] */
    uint64_t         *pc;          /* AArch64: &env->pc, x86_64: &env->eip */
    uint8_t          *vregs_base;  /* Vector register file base */
    uint32_t          vreg_stride; /* Bytes between vector regs (256 ARM64, 16 x86) */
    uint32_t          num_gprs;    /* 32 (AArch64) or 16 (x86_64) */
    uint32_t          num_vregs;   /* 32 (AArch64) or 16 (x86_64) */
    uint32_t          guest_arch;  /* LemuArchId */
    void             *env;         /* Raw CPUArchState* */
    LemuRamPtrFn      ram_ptr;     /* Safe SoftMMU TLB -> Host RAM fast-path */
    const volatile uint32_t *exit_req; /* Non-zero when host interrupt/exit requested */
    uint64_t         *cc_src;      /* x86_64: &env->cc_src (explicit EFLAGS when cc_op==0) */
    uint32_t         *cc_op;       /* x86_64: &env->cc_op (0 == CC_OP_EFLAGS) */
    int32_t           df;          /* x86_64: env->df (+1 forward, -1 backward) */
} LemuNativeCpuView;

static inline uint8_t *lemu_vreg_ptr(LemuNativeCpuView *cpu, uint32_t idx)
{
    return cpu->vregs_base + (size_t)idx * (size_t)cpu->vreg_stride;
}

typedef int (*LemuNativeFn)(LemuNativeCpuView *cpu);

typedef struct LemuNativeEntry {
    uint64_t guest_hash_lo;
    uint64_t guest_hash_hi;
    uint32_t guest_size;
    uint32_t flags;
    const char *name;
    LemuNativeFn fn;
} LemuNativeEntry;

typedef struct LemuNativeModule {
    uint32_t abi_version;
    uint32_t host_arch;
    uint32_t guest_arch;
    uint32_t entry_count;
    const char *build_info;
    const LemuNativeEntry *entries;
} LemuNativeModule;

typedef struct LemuNativeStats {
    bool enabled;
    uint32_t loaded_blocks;
    uint64_t hits;
    uint64_t fallbacks;
    char so_path[1024];
} LemuNativeStats;

void lemu_native_init(void);
void lemu_native_shutdown(void);
extern bool g_lemu_native_enabled;

static inline bool lemu_native_is_enabled(void)
{
    return __builtin_expect(g_lemu_native_enabled, 0);
}

LemuNativeFn lemu_native_lookup(uint64_t guest_hash_lo,
                                uint64_t guest_hash_hi,
                                uint32_t flags,
                                uint16_t guest_size);

void lemu_native_get_stats(LemuNativeStats *out);

#ifndef LEMU_AOT_STANDALONE_TEST
typedef struct CPUState CPUState;
typedef struct TranslationBlock TranslationBlock;
bool lemu_native_dispatch(CPUState *cpu, TranslationBlock *tb);
#else
bool lemu_native_dispatch_view(LemuNativeCpuView *view, LemuNativeFn fn);
#endif

#endif /* EXEC_LEMU_NATIVE_H */
