/*
 * LEMU Tier-2 Native-ization Engine (lemu-native.c)
 *
 * Dynamically loads hardware-specialized native shared libraries (.so)
 * produced by lemu-nativeize.py and dispatches hot Guest TBs directly to
 * host-compiled native code (Integer + Safe RAM Fast-Path + SIMD/Crypto)
 * with seamless TCG fallback.
 *
 * Copyright (c) 2026 LEMU Project
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#ifndef LEMU_AOT_STANDALONE_TEST
#include "qemu/osdep.h"
#include "hw/core/cpu.h"
#include "exec/translation-block.h"
#include "accel/tcg/probe.h"
#include "accel/tcg/cpu-mmu-index.h"
#include "cpu.h"
#else
#define _GNU_SOURCE
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#endif

#include "exec/lemu-aot.h"
#include "exec/lemu-native.h"

#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

static inline uint32_t lemu_native_host_arch(void)
{
#if defined(__x86_64__) || defined(_M_X64)
    return LEMU_ARCH_X86_64;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return LEMU_ARCH_AARCH64;
#elif defined(__riscv) && (__riscv_xlen == 64)
    return LEMU_ARCH_RISCV64;
#else
    return LEMU_ARCH_UNKNOWN;
#endif
}

static inline uint32_t lemu_native_guest_arch(void)
{
#if defined(TARGET_X86_64)
    return LEMU_ARCH_X86_64;
#elif defined(TARGET_AARCH64)
    return LEMU_ARCH_AARCH64;
#elif defined(TARGET_RISCV64)
    return LEMU_ARCH_RISCV64;
#else
    return LEMU_ARCH_UNKNOWN;
#endif
}

typedef struct LemuNativeSlot {
    uint64_t hash_lo;
    uint64_t hash_hi;
    uint32_t guest_size;
    uint32_t flags;
    LemuNativeFn fn;
} LemuNativeSlot;

typedef struct LemuNativeState {
    bool initialized;
    bool enabled;
    void *dl_handle;
    char so_path[1024];

    LemuNativeSlot *table;
    uint32_t table_cap;
    uint32_t loaded_blocks;

    uint64_t stat_hits;
    uint64_t stat_fallbacks;
} LemuNativeState;

static LemuNativeState g_native;

bool g_lemu_native_enabled = false;

void lemu_native_init(void)
{
    if (g_native.initialized) {
        return;
    }

    const char *so_path = getenv("LEMU_NATIVE_SO");
    if (!so_path || so_path[0] == '\0') {
        g_native.initialized = true;
        g_native.enabled = false;
    g_lemu_native_enabled = false;
        return;
    }

#if defined(__linux__) || defined(__APPLE__)
    void *handle = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        fprintf(stderr, "[lemu-native] failed to dlopen %s: %s\n",
                so_path, dlerror());
        g_native.initialized = true;
        g_native.enabled = false;
    g_lemu_native_enabled = false;
        return;
    }

    const LemuNativeModule *mod =
        (const LemuNativeModule *)dlsym(handle, LEMU_NATIVE_SYMBOL_NAME);
    if (!mod || mod->abi_version != LEMU_NATIVE_ABI_VERSION) {
        fprintf(stderr, "[lemu-native] invalid ABI in %s (got %u, expect %u)\n",
                so_path, mod ? mod->abi_version : 0, LEMU_NATIVE_ABI_VERSION);
        dlclose(handle);
        g_native.initialized = true;
        g_native.enabled = false;
    g_lemu_native_enabled = false;
        return;
    }

    if (mod->host_arch != lemu_native_host_arch() ||
        (lemu_native_guest_arch() != LEMU_ARCH_UNKNOWN &&
         mod->guest_arch != lemu_native_guest_arch())) {
        fprintf(stderr, "[lemu-native] arch mismatch in %s (host=%u guest=%u)\n",
                so_path, mod->host_arch, mod->guest_arch);
        dlclose(handle);
        g_native.initialized = true;
        g_native.enabled = false;
    g_lemu_native_enabled = false;
        return;
    }

    if (mod->entry_count == 0 || !mod->entries) {
        dlclose(handle);
        g_native.initialized = true;
        g_native.enabled = false;
    g_lemu_native_enabled = false;
        return;
    }

    uint32_t cap = 64;
    while (cap < mod->entry_count * 2) {
        cap <<= 1;
    }
    LemuNativeSlot *table = calloc(cap, sizeof(LemuNativeSlot));
    if (!table) {
        dlclose(handle);
        g_native.initialized = true;
        g_native.enabled = false;
    g_lemu_native_enabled = false;
        return;
    }

    uint32_t mask = cap - 1;
    uint32_t inserted = 0;
    for (uint32_t i = 0; i < mod->entry_count; i++) {
        const LemuNativeEntry *e = &mod->entries[i];
        if (!e->fn || e->guest_size == 0) {
            continue;
        }
        uint32_t slot = (uint32_t)(e->guest_hash_lo & mask);
        while (table[slot].fn != NULL) {
            slot = (slot + 1) & mask;
        }
        table[slot].hash_lo = e->guest_hash_lo;
        table[slot].hash_hi = e->guest_hash_hi;
        table[slot].guest_size = e->guest_size;
        table[slot].flags = e->flags;
        table[slot].fn = e->fn;
        inserted++;
    }

    g_native.dl_handle = handle;
    g_native.table = table;
    g_native.table_cap = cap;
    g_native.loaded_blocks = inserted;
    snprintf(g_native.so_path, sizeof(g_native.so_path), "%s", so_path);
    g_native.enabled = true;
    g_lemu_native_enabled = true;
    g_native.initialized = true;

    fprintf(stderr, "[lemu-native] loaded %u hardware-native blocks from %s (%s)\n",
            inserted, so_path, mod->build_info ? mod->build_info : "native");
    atexit(lemu_native_shutdown);
#else
    g_native.initialized = true;
    g_native.enabled = false;
    g_lemu_native_enabled = false;
#endif
}

void lemu_native_shutdown(void)
{
    if (!g_native.initialized) {
        return;
    }

    const char *stats_str = getenv("LEMU_AOT_STATS");
    if (g_native.enabled && stats_str && stats_str[0] == '1') {
        fprintf(stderr,
                "[lemu-native] stats: blocks=%u hits=%llu fallbacks=%llu\n",
                g_native.loaded_blocks,
                (unsigned long long)__atomic_load_n(&g_native.stat_hits, __ATOMIC_RELAXED),
                (unsigned long long)__atomic_load_n(&g_native.stat_fallbacks, __ATOMIC_RELAXED));
    }

    free(g_native.table);
    g_native.table = NULL;
    g_native.table_cap = 0;
    g_native.loaded_blocks = 0;

#if defined(__linux__) || defined(__APPLE__)
    if (g_native.dl_handle) {
        dlclose(g_native.dl_handle);
        g_native.dl_handle = NULL;
    }
#endif
    g_native.enabled = false;
    g_lemu_native_enabled = false;
    g_native.initialized = false;
}

LemuNativeFn lemu_native_lookup(uint64_t guest_hash_lo,
                                uint64_t guest_hash_hi,
                                uint32_t flags,
                                uint16_t guest_size)
{
    if (!g_native.enabled || !g_native.table || g_native.table_cap == 0) {
        return NULL;
    }

    uint32_t mask = g_native.table_cap - 1;
    uint32_t slot = (uint32_t)(guest_hash_lo & mask);
    for (uint32_t probe = 0; probe < g_native.table_cap; probe++) {
        const LemuNativeSlot *s = &g_native.table[slot];
        if (!s->fn) {
            return NULL;
        }
        if (s->hash_lo == guest_hash_lo &&
            s->hash_hi == guest_hash_hi &&
            s->guest_size == (uint32_t)guest_size &&
            (s->flags == 0 || s->flags == flags)) {
            return s->fn;
        }
        slot = (slot + 1) & mask;
    }
    return NULL;
}

void lemu_native_get_stats(LemuNativeStats *out)
{
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->enabled = g_native.enabled;
    out->loaded_blocks = g_native.loaded_blocks;
    out->hits = __atomic_load_n(&g_native.stat_hits, __ATOMIC_RELAXED);
    out->fallbacks = __atomic_load_n(&g_native.stat_fallbacks, __ATOMIC_RELAXED);
    snprintf(out->so_path, sizeof(out->so_path), "%s", g_native.so_path);
}

#ifndef LEMU_AOT_STANDALONE_TEST
/*
 * Safe SoftMMU TLB fast-path: returns direct Host RAM pointer if the entire
 * [addr, addr + size) access fits within a single 4KB page and hits the
 * TCG SoftMMU TLB without fault or MMIO. Otherwise returns NULL so the
 * native-ized block cleanly falls back to Tier-1 AOT / Tier-0 TCG.
 */
static void *lemu_softmmu_ram_ptr(void *env_ptr, uint64_t addr,
                                  uint32_t size, bool is_write)
{
#ifndef CONFIG_USER_ONLY
    if (size == 0 || ((addr & 0xfffULL) + (uint64_t)size) > 4096ULL) {
        return NULL;
    }
    CPUArchState *env = (CPUArchState *)env_ptr;
    int mmu_idx = cpu_mmu_index(env_cpu(env), false);
    return tlb_vaddr_to_host(env, (vaddr)addr,
                             is_write ? MMU_DATA_STORE : MMU_DATA_LOAD,
                             mmu_idx);
#else
    (void)env_ptr; (void)addr; (void)size; (void)is_write;
    return NULL;
#endif
}

bool lemu_native_dispatch(CPUState *cpu, TranslationBlock *tb)
{
    LemuNativeFn fn = (LemuNativeFn)tb->lemu_native_fn;
    if (!fn) {
        return false;
    }

    CPUArchState *env = cpu_env(cpu);
    LemuNativeCpuView view;

#if defined(TARGET_AARCH64)
    view.gprs = env->xregs;
    view.pc = &env->pc;
    view.vregs_base = (uint8_t *)env->vfp.zregs;
    view.vreg_stride = (uint32_t)sizeof(env->vfp.zregs[0]);
    view.num_gprs = 32;
    view.num_vregs = 32;
    view.guest_arch = LEMU_ARCH_AARCH64;
    view.env = env;
    view.ram_ptr = lemu_softmmu_ram_ptr;
    view.exit_req = (const volatile uint32_t *)&cpu->exit_request;
    view.cc_src = NULL;
    view.cc_op = NULL;
    view.df = 0;
#elif defined(TARGET_X86_64)
    view.gprs = (uint64_t *)env->regs;
    view.pc = (uint64_t *)&env->eip;
    view.vregs_base = (uint8_t *)env->xmm_regs;
    view.vreg_stride = (uint32_t)sizeof(env->xmm_regs[0]);
    view.num_gprs = 16;
    view.num_vregs = 16;
    view.guest_arch = LEMU_ARCH_X86_64;
    view.env = env;
    view.ram_ptr = lemu_softmmu_ram_ptr;
    view.exit_req = (const volatile uint32_t *)&cpu->exit_request;
    view.cc_src = (uint64_t *)&env->cc_src;
    view.cc_op = &env->cc_op;
    view.df = env->df;
#else
    (void)env;
    return false;
#endif

    if (fn(&view) == LEMU_NATIVE_HANDLED) {
        __atomic_fetch_add(&g_native.stat_hits, 1, __ATOMIC_RELAXED);
        return true;
    }

    __atomic_fetch_add(&g_native.stat_fallbacks, 1, __ATOMIC_RELAXED);
    return false;
}
#else
bool lemu_native_dispatch_view(LemuNativeCpuView *view, LemuNativeFn fn)
{
    if (!fn || !view) {
        return false;
    }
    if (fn(view) == LEMU_NATIVE_HANDLED) {
        __atomic_fetch_add(&g_native.stat_hits, 1, __ATOMIC_RELAXED);
        return true;
    }
    __atomic_fetch_add(&g_native.stat_fallbacks, 1, __ATOMIC_RELAXED);
    return false;
}
#endif
