/*
 * LEMU Tier-2 Native-ization Engine (lemu-native.h)
 *
 * Loads hardware-specialized native shared libraries (.so compiled with
 * -O3 -march=native / -mcpu=native) generated from post-precompile/runtime
 * hot profiles, supporting:
 *   - 64-bit Integer ALU & Branches
 *   - Safe Guest RAM Load/Store Fast-Path (via SoftMMU TLB lookup + TCG fallback)
 *   - 128-bit SIMD (NEON <-> SSE2/AVX2) & Crypto (ARMv8 AES <-> AES-NI)
 *
 * Copyright (c) 2026 LEMU Project
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#ifndef EXEC_LEMU_NATIVE_H
#define EXEC_LEMU_NATIVE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define LEMU_NATIVE_ABI_VERSION  2
#define LEMU_NATIVE_SYMBOL_NAME  "lemu_native_module"

#define LEMU_NATIVE_FALLBACK     0
#define LEMU_NATIVE_HANDLED      1

/*
 * Fast Guest RAM translator backed by QEMU's tlb_vaddr_to_host().
 * Returns direct host pointer on SoftMMU TLB hit (same-page), or NULL on
 * TLB miss / MMIO / page fault / cross-page access (triggering TCG fallback).
 */
typedef void *(*LemuRamPtrFn)(void *env, uint64_t vaddr,
                              uint32_t size, bool is_write);

/*
 * Stable, QEMU-header-independent CPU register & memory view passed to
 * native-ized functions in lemu-native.so. Zero-copy aliases CPUArchState.
 */
typedef struct LemuNativeCpuView {
    uint64_t    *gprs;        /* AArch64: env->xregs[0..31], x86_64: env->regs[0..15] */
    uint64_t    *pc;          /* AArch64: &env->pc, x86_64: &env->eip */
    uint8_t     *vregs_base;  /* Vector register file base (low 128-bit lane per reg) */
    uint32_t     vreg_stride; /* Bytes between consecutive vector regs (256 ARM64, 16 x86) */
    uint32_t     num_gprs;    /* 32 (AArch64) or 16 (x86_64) */
    uint32_t     num_vregs;   /* 32 (AArch64) or 16 (x86_64) */
    uint32_t     guest_arch;  /* LemuArchId */
    void        *env;         /* Raw CPUArchState* passed to ram_ptr() */
    LemuRamPtrFn ram_ptr;     /* Safe SoftMMU TLB -> Host RAM fast-path */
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

/* Runtime lifecycle */
void lemu_native_init(void);
void lemu_native_shutdown(void);
bool lemu_native_is_enabled(void);

/* O(1) lock-free lookup by 128-bit guest instruction content hash */
LemuNativeFn lemu_native_lookup(uint64_t guest_hash_lo,
                                uint64_t guest_hash_hi,
                                uint32_t flags,
                                uint16_t guest_size);

/* Telemetry */
void lemu_native_get_stats(LemuNativeStats *out);

#ifndef LEMU_AOT_STANDALONE_TEST
typedef struct CPUState CPUState;
typedef struct TranslationBlock TranslationBlock;

/* Called from accel/tcg/cpu-exec.c (cpu_tb_exec) */
bool lemu_native_dispatch(CPUState *cpu, TranslationBlock *tb);
#else
bool lemu_native_dispatch_view(LemuNativeCpuView *view, LemuNativeFn fn);
#endif

#endif /* EXEC_LEMU_NATIVE_H */
