/*
 * LEMU AOT (Ahead-Of-Time) Persistent TranslationBlock Cache
 *
 * Implements a lock-free mmap read path (with mutex-protected recording/flushing) for
 * content-addressed guest instruction hashing and deterministic
 * x86_64 / AArch64 relocation patching.
 *
 * Copyright (c) 2026 LEMU Project
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#ifndef LEMU_AOT_STANDALONE_TEST
#include "qemu/osdep.h"
#include "exec/translation-block.h"
#else
#define _GNU_SOURCE
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <pthread.h>
#define CF_PCREL        0x00020000
#define CF_SINGLE_STEP  0x00000800
#define CF_BP_PAGE      0x00040000
struct TranslationBlock {
    uint64_t pc;
    uint64_t cs_base;
    uint32_t flags;
    uint32_t cflags;
    uint16_t size;
    uint16_t icount;
    uint16_t jmp_reset_offset[2];
    uint16_t jmp_insn_offset[2];
};
#endif

#include "exec/lemu-aot.h"

#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

/* Detect host architecture at compile time */
static inline LemuArchId lemu_host_arch(void)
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

/* Detect guest architecture at compile time (for qemu-system targets) */
static inline LemuArchId lemu_guest_arch(void)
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

/* SplitMix64 avalanche helper */
static inline uint64_t splitmix64(uint64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/* Fast 128-bit content hash for guest instruction bytes */
void lemu_aot_hash128(const void *data, size_t len,
                      uint64_t *out_lo, uint64_t *out_hi)
{
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h1 = 0xcbf29ce484222325ULL ^ (uint64_t)len;
    uint64_t h2 = 0x100000001b3ULL ^ ((uint64_t)len * 0x9e3779b97f4a7c15ULL);
    size_t i = 0;

    while (i + 8 <= len) {
        uint64_t v;
        memcpy(&v, p + i, 8);
        h1 ^= v;
        h1 *= 0x100000001b3ULL;
        h2 ^= splitmix64(v + i);
        h2 = (h2 << 27) | (h2 >> 37);
        h2 *= 0x94d049bb133111ebULL;
        i += 8;
    }

    uint64_t tail = 0;
    size_t rem = len - i;
    if (rem > 0) {
        memcpy(&tail, p + i, rem);
        h1 ^= tail;
        h1 *= 0x100000001b3ULL;
        h2 ^= splitmix64(tail ^ (uint64_t)rem);
    }

    *out_lo = splitmix64(h1 ^ (h2 >> 17));
    *out_hi = splitmix64(h2 ^ (h1 << 13));
}

/* Compute fast O(1) prefix key before knowing tb->size */
static inline uint64_t lemu_prefix_key(uint64_t phys_pc,
                                       uint32_t flags,
                                       uint32_t cflags,
                                       uint64_t cs_base,
                                       const void *host_pc)
{
    uint32_t first4 = 0;
    size_t page_rem = 4096U - (size_t)(phys_pc & 0xfffULL);
    size_t copy_n = page_rem < sizeof(first4) ? page_rem : sizeof(first4);
    memcpy(&first4, host_pc, copy_n);

    uint64_t k = (phys_pc & 0xfffULL);
    k ^= ((uint64_t)flags << 12);
    k ^= ((uint64_t)(cflags & ~0x1ffU) << 32);
    k = splitmix64(k ^ cs_base);
    k = splitmix64(k ^ (uint64_t)first4);
    return k;
}

/* Compute binary fingerprint so AOT helper offsets match exact executable */
static uint64_t lemu_binary_fingerprint(void)
{
    uint64_t fp = 0x4c454d5546503031ULL; /* "LEMUFP01" */
    fp ^= ((uint64_t)lemu_host_arch() << 8) | (uint64_t)lemu_guest_arch();

#if defined(__linux__)
    int fd = open("/proc/self/exe", O_RDONLY);
    if (fd >= 0) {
        struct stat st;
        if (fstat(fd, &st) == 0) {
            fp = splitmix64(fp ^ (uint64_t)st.st_size);
            uint8_t buf[4096];
            ssize_t n = read(fd, buf, sizeof(buf));
            if (n > 0) {
                uint64_t lo, hi;
                lemu_aot_hash128(buf, (size_t)n, &lo, &hi);
                fp = splitmix64(fp ^ lo ^ hi);
            }
            if (st.st_size > (off_t)sizeof(buf) &&
                lseek(fd, st.st_size - (off_t)sizeof(buf), SEEK_SET) >= 0) {
                ssize_t n2 = read(fd, buf, sizeof(buf));
                if (n2 > 0) {
                    uint64_t lo2, hi2;
                    lemu_aot_hash128(buf, (size_t)n2, &lo2, &hi2);
                    fp = splitmix64(fp ^ lo2 ^ hi2);
                }
            }
        }
        close(fd);
    }
#endif
    return fp;
}

/* Per-thread active recording state (zero contention across MTTCG threads) */
typedef struct LemuThreadRecordCtx {
    bool active;
    bool uncacheable;
    const uint8_t *code_buf_rw;
    const void *tb_ptr;
    uint32_t reloc_count;
    LemuAotReloc relocs[LEMU_AOT_MAX_RELOCS];
} LemuThreadRecordCtx;

static __thread LemuThreadRecordCtx tls_rec;

/* Global AOT runtime state */
typedef struct LemuAotState {
    bool initialized;
    LemuAotMode mode;
    bool print_stats;
    char cache_path[1024];
    FILE *profile_fp;

    /* Runtime anchors in current process */
    const void *code_anchor; /* &lemu_aot_init */
    const void *main_fbase;  /* dladdr fbase of main binary (if available) */
    const void *epilogue_rx;
    const void *tb_ret_rx;

    /* Read-only mmap view of loaded .lemu-aot file */
    void *mmap_base;
    size_t mmap_size;
    const LemuAotHeader *hdr;
    const LemuAotEntry *entries;
    const LemuAotBucket *buckets;
    const LemuAotReloc *relocs;
    const uint8_t *blob;

    /* Mutable recording buffers (protected by rec_lock) */
    pthread_mutex_t rec_lock;
    LemuAotEntry *rec_entries;
    size_t rec_entry_count;
    size_t rec_entry_cap;

    LemuAotReloc *rec_relocs;
    size_t rec_reloc_count;
    size_t rec_reloc_cap;

    uint8_t *rec_blob;
    size_t rec_blob_size;
    size_t rec_blob_cap;

    /* Dedup hash set during recording (open-addressing of guest_hash_lo) */
    uint64_t *rec_seen;
    size_t rec_seen_cap;

    /* Atomic telemetry counters */
    uint64_t stat_hits;
    uint64_t stat_misses;
    uint64_t stat_reloc_fail;
    uint64_t stat_recorded;
    uint64_t stat_skipped;
} LemuAotState;

static LemuAotState g_aot = {
    .rec_lock = PTHREAD_MUTEX_INITIALIZER,
};

void lemu_aot_set_runtime_anchors(const void *epilogue, const void *tb_ret)
{
    g_aot.epilogue_rx = epilogue;
    g_aot.tb_ret_rx = tb_ret;
}

bool g_lemu_aot_enabled = false;
bool g_lemu_aot_recording = false;

static bool lemu_addr_in_main_binary(const void *addr)
{
#if defined(__linux__) || defined(__APPLE__)
    if (g_aot.main_fbase != NULL) {
        Dl_info info;
        if (dladdr(addr, &info) != 0 && info.dli_fbase != NULL) {
            return info.dli_fbase == g_aot.main_fbase;
        }
    }
#endif
    /* Fallback: require address within +/- 512MB of code anchor */
    intptr_t diff = (intptr_t)addr - (intptr_t)g_aot.code_anchor;
    return diff > -(512LL * 1024 * 1024) && diff < (512LL * 1024 * 1024);
}

static bool lemu_load_cache_file(const char *path)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return false;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(LemuAotHeader)) {
        close(fd);
        return false;
    }

    size_t sz = (size_t)st.st_size;
    void *base = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) {
        return false;
    }

    const LemuAotHeader *hdr = (const LemuAotHeader *)base;
    if (hdr->magic != LEMU_AOT_MAGIC || hdr->version != LEMU_AOT_VERSION) {
        fprintf(stderr, "[lemu-aot] bad magic/version in %s, ignoring cache\n", path);
        munmap(base, sz);
        return false;
    }

    if (hdr->host_arch != (uint32_t)lemu_host_arch() ||
        hdr->guest_arch != (uint32_t)lemu_guest_arch()) {
        fprintf(stderr, "[lemu-aot] arch mismatch in %s, ignoring cache\n", path);
        munmap(base, sz);
        return false;
    }

    uint64_t expected_fp = lemu_binary_fingerprint();
    const char *relax = getenv("LEMU_AOT_RELAX_FP");
    if (hdr->binary_fingerprint != expected_fp && !(relax && relax[0] == '1')) {
        fprintf(stderr, "[lemu-aot] binary fingerprint mismatch in %s, ignoring cache\n", path);
        munmap(base, sz);
        return false;
    }

    /* Validate section bounds */
    uint64_t entries_bytes = (uint64_t)hdr->entry_count * sizeof(LemuAotEntry);
    uint64_t buckets_bytes = (uint64_t)hdr->bucket_count * sizeof(LemuAotBucket);
    uint64_t relocs_bytes  = (uint64_t)hdr->reloc_count * sizeof(LemuAotReloc);

    if (hdr->bucket_count == 0 ||
        (hdr->bucket_count & (hdr->bucket_count - 1)) != 0 ||
        hdr->entries_offset > sz || entries_bytes > sz - hdr->entries_offset ||
        hdr->buckets_offset > sz || buckets_bytes > sz - hdr->buckets_offset ||
        hdr->relocs_offset > sz  || relocs_bytes  > sz - hdr->relocs_offset ||
        hdr->blob_offset > sz    || hdr->blob_size > sz - hdr->blob_offset) {
        fprintf(stderr, "[lemu-aot] corrupted cache bounds in %s\n", path);
        munmap(base, sz);
        return false;
    }

    g_aot.mmap_base = base;
    g_aot.mmap_size = sz;
    g_aot.hdr = hdr;
    g_aot.entries = (const LemuAotEntry *)((const uint8_t *)base + hdr->entries_offset);
    g_aot.buckets = (const LemuAotBucket *)((const uint8_t *)base + hdr->buckets_offset);
    g_aot.relocs = (const LemuAotReloc *)((const uint8_t *)base + hdr->relocs_offset);
    g_aot.blob = (const uint8_t *)base + hdr->blob_offset;

    fprintf(stderr, "[lemu-aot] loaded %u precompiled TBs (%zu KB) from %s\n",
            hdr->entry_count, sz / 1024, path);
    return true;
}

static bool lemu_rec_ensure_caps(size_t add_entries, size_t add_relocs, size_t add_blob)
{
    if (g_aot.rec_entry_count + add_entries > g_aot.rec_entry_cap) {
        size_t ncap = g_aot.rec_entry_cap ? g_aot.rec_entry_cap * 2 : 4096;
        while (ncap < g_aot.rec_entry_count + add_entries) {
            ncap *= 2;
        }
        LemuAotEntry *p = realloc(g_aot.rec_entries, ncap * sizeof(LemuAotEntry));
        if (!p) {
            return false;
        }
        g_aot.rec_entries = p;
        g_aot.rec_entry_cap = ncap;
    }

    if (g_aot.rec_reloc_count + add_relocs > g_aot.rec_reloc_cap) {
        size_t ncap = g_aot.rec_reloc_cap ? g_aot.rec_reloc_cap * 2 : 16384;
        while (ncap < g_aot.rec_reloc_count + add_relocs) {
            ncap *= 2;
        }
        LemuAotReloc *p = realloc(g_aot.rec_relocs, ncap * sizeof(LemuAotReloc));
        if (!p) {
            return false;
        }
        g_aot.rec_relocs = p;
        g_aot.rec_reloc_cap = ncap;
    }

    if (g_aot.rec_blob_size + add_blob > g_aot.rec_blob_cap) {
        size_t ncap = g_aot.rec_blob_cap ? g_aot.rec_blob_cap * 2 : (4 * 1024 * 1024);
        while (ncap < g_aot.rec_blob_size + add_blob) {
            ncap *= 2;
        }
        uint8_t *p = realloc(g_aot.rec_blob, ncap);
        if (!p) {
            return false;
        }
        g_aot.rec_blob = p;
        g_aot.rec_blob_cap = ncap;
    }
    return true;
}

static bool lemu_rec_seen_insert(uint64_t hash_key)
{
    if (hash_key == 0) {
        hash_key = 1;
    }
    if (g_aot.rec_seen_cap == 0 ||
        (g_aot.rec_entry_count + 1) * 2 >= g_aot.rec_seen_cap) {
        size_t ncap = g_aot.rec_seen_cap ? g_aot.rec_seen_cap * 2 : 8192;
        uint64_t *nset = calloc(ncap, sizeof(uint64_t));
        if (!nset) {
            return false;
        }
        size_t mask = ncap - 1;
        for (size_t i = 0; i < g_aot.rec_seen_cap; i++) {
            uint64_t k = g_aot.rec_seen[i];
            if (k != 0) {
                size_t slot = k & mask;
                while (nset[slot] != 0) {
                    slot = (slot + 1) & mask;
                }
                nset[slot] = k;
            }
        }
        free(g_aot.rec_seen);
        g_aot.rec_seen = nset;
        g_aot.rec_seen_cap = ncap;
    }

    size_t mask = g_aot.rec_seen_cap - 1;
    size_t slot = hash_key & mask;
    while (g_aot.rec_seen[slot] != 0) {
        if (g_aot.rec_seen[slot] == hash_key) {
            return false; /* already recorded */
        }
        slot = (slot + 1) & mask;
    }
    g_aot.rec_seen[slot] = hash_key;
    return true;
}

static bool lemu_save_cache_file(const char *path)
{
    pthread_mutex_lock(&g_aot.rec_lock);

    /* In hybrid mode, merge previously loaded entries with newly recorded ones */
    size_t base_entries = (g_aot.mode == LEMU_AOT_MODE_HYBRID && g_aot.hdr)
                          ? g_aot.hdr->entry_count : 0;
    size_t total_entries = base_entries + g_aot.rec_entry_count;
    if (total_entries == 0) {
        pthread_mutex_unlock(&g_aot.rec_lock);
        return true;
    }

    size_t base_relocs = (base_entries > 0) ? g_aot.hdr->reloc_count : 0;
    size_t total_relocs = base_relocs + g_aot.rec_reloc_count;
    size_t base_blob = (base_entries > 0) ? g_aot.hdr->blob_size : 0;
    size_t total_blob = base_blob + g_aot.rec_blob_size;

    /* Power-of-2 bucket table with <= 50% load factor */
    uint32_t bucket_count = 1024;
    while ((size_t)bucket_count < total_entries * 3) {
        bucket_count <<= 1;
    }

    LemuAotEntry *all_entries = malloc(total_entries * sizeof(LemuAotEntry));
    LemuAotBucket *buckets = malloc(bucket_count * sizeof(LemuAotBucket));
    if (!all_entries || !buckets) {
        free(all_entries);
        free(buckets);
        pthread_mutex_unlock(&g_aot.rec_lock);
        return false;
    }

    if (base_entries > 0) {
        memcpy(all_entries, g_aot.entries, base_entries * sizeof(LemuAotEntry));
    }
    for (size_t i = 0; i < g_aot.rec_entry_count; i++) {
        LemuAotEntry e = g_aot.rec_entries[i];
        e.code_offset += (uint32_t)base_blob;
        e.reloc_index += (uint32_t)base_relocs;
        all_entries[base_entries + i] = e;
    }

    for (uint32_t i = 0; i < bucket_count; i++) {
        buckets[i].prefix_key = 0;
        buckets[i].entry_idx = UINT32_MAX;
        buckets[i].next_idx = UINT32_MAX;
    }

    uint32_t mask = bucket_count - 1;
    for (uint32_t i = 0; i < (uint32_t)total_entries; i++) {
        uint64_t pk = all_entries[i].prefix_key;
        uint32_t slot = (uint32_t)(pk & mask);
        while (buckets[slot].entry_idx != UINT32_MAX) {
            slot = (slot + 1) & mask;
        }
        buckets[slot].prefix_key = pk;
        buckets[slot].entry_idx = i;
        buckets[slot].next_idx = UINT32_MAX;
    }

    LemuAotHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = LEMU_AOT_MAGIC;
    hdr.version = LEMU_AOT_VERSION;
    hdr.host_arch = (uint32_t)lemu_host_arch();
    hdr.guest_arch = (uint32_t)lemu_guest_arch();
    hdr.binary_fingerprint = lemu_binary_fingerprint();
    hdr.entry_count = (uint32_t)total_entries;
    hdr.reloc_count = (uint32_t)total_relocs;
    hdr.bucket_count = bucket_count;

    uint64_t off = sizeof(LemuAotHeader);
    hdr.entries_offset = off;
    off += total_entries * sizeof(LemuAotEntry);
    hdr.buckets_offset = off;
    off += (uint64_t)bucket_count * sizeof(LemuAotBucket);
    hdr.relocs_offset = off;
    off += total_relocs * sizeof(LemuAotReloc);
    hdr.blob_offset = off;
    hdr.blob_size = total_blob;

    char tmp_path[1100];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", path, (int)getpid());
    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) {
        fprintf(stderr, "[lemu-aot] failed to open %s: %s\n", tmp_path, strerror(errno));
        free(all_entries);
        free(buckets);
        pthread_mutex_unlock(&g_aot.rec_lock);
        return false;
    }

    bool ok = true;
    ok = ok && (fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
    ok = ok && (fwrite(all_entries, sizeof(LemuAotEntry), total_entries, fp) == total_entries);
    ok = ok && (fwrite(buckets, sizeof(LemuAotBucket), bucket_count, fp) == bucket_count);
    if (base_relocs > 0) {
        ok = ok && (fwrite(g_aot.relocs, sizeof(LemuAotReloc), base_relocs, fp) == base_relocs);
    }
    if (g_aot.rec_reloc_count > 0) {
        ok = ok && (fwrite(g_aot.rec_relocs, sizeof(LemuAotReloc),
                           g_aot.rec_reloc_count, fp) == g_aot.rec_reloc_count);
    }
    if (base_blob > 0) {
        ok = ok && (fwrite(g_aot.blob, 1, base_blob, fp) == base_blob);
    }
    if (g_aot.rec_blob_size > 0) {
        ok = ok && (fwrite(g_aot.rec_blob, 1, g_aot.rec_blob_size, fp) == g_aot.rec_blob_size);
    }

    if (fclose(fp) != 0) {
        ok = false;
    }

    free(all_entries);
    free(buckets);

    if (ok) {
        if (rename(tmp_path, path) != 0) {
            unlink(tmp_path);
            ok = false;
        } else {
            fprintf(stderr, "[lemu-aot] saved %zu TBs (%zu KB blob) to %s\n",
                    total_entries, total_blob / 1024, path);
        }
    } else {
        unlink(tmp_path);
    }

    pthread_mutex_unlock(&g_aot.rec_lock);
    return ok;
}

void lemu_aot_init(void)
{
    if (g_aot.initialized) {
        return;
    }

    const char *path = getenv("LEMU_AOT_FILE");
    const char *mode_str = getenv("LEMU_AOT_MODE");
    const char *stats_str = getenv("LEMU_AOT_STATS");

    if (!path || path[0] == '\0') {
        g_aot.mode = LEMU_AOT_MODE_OFF;
        g_aot.initialized = true;
        return;
    }

    snprintf(g_aot.cache_path, sizeof(g_aot.cache_path), "%s", path);
    g_aot.print_stats = (stats_str && stats_str[0] == '1');
    g_aot.code_anchor = (const void *)&lemu_aot_init;

#if defined(__linux__) || defined(__APPLE__)
    {
        Dl_info info;
        if (dladdr(g_aot.code_anchor, &info) != 0) {
            g_aot.main_fbase = info.dli_fbase;
        }
    }
#endif

    if (!mode_str || strcmp(mode_str, "load") == 0) {
        g_aot.mode = LEMU_AOT_MODE_LOAD;
    } else if (strcmp(mode_str, "record") == 0) {
        g_aot.mode = LEMU_AOT_MODE_RECORD;
    } else if (strcmp(mode_str, "hybrid") == 0) {
        g_aot.mode = LEMU_AOT_MODE_HYBRID;
    } else {
        g_aot.mode = LEMU_AOT_MODE_OFF;
    }

    if (g_aot.mode == LEMU_AOT_MODE_LOAD || g_aot.mode == LEMU_AOT_MODE_HYBRID) {
        lemu_load_cache_file(g_aot.cache_path);
    }

    const char *prof_path = getenv("LEMU_NATIVE_PROFILE");
    if (prof_path && prof_path[0] != '\0' &&
        (g_aot.mode == LEMU_AOT_MODE_RECORD || g_aot.mode == LEMU_AOT_MODE_HYBRID)) {
        g_aot.profile_fp = fopen(prof_path, "wb");
    }

    g_aot.initialized = true;
    g_lemu_aot_enabled = (g_aot.mode != LEMU_AOT_MODE_OFF);
    g_lemu_aot_recording = (g_aot.mode == LEMU_AOT_MODE_RECORD ||
                            g_aot.mode == LEMU_AOT_MODE_HYBRID);
    atexit(lemu_aot_shutdown);
}

bool lemu_aot_flush(void)
{
    if (!g_aot.initialized) {
        return false;
    }
    if (g_aot.mode != LEMU_AOT_MODE_RECORD && g_aot.mode != LEMU_AOT_MODE_HYBRID) {
        return true;
    }
    if (g_aot.profile_fp) {
        pthread_mutex_lock(&g_aot.rec_lock);
        fflush(g_aot.profile_fp);
        pthread_mutex_unlock(&g_aot.rec_lock);
    }
    return lemu_save_cache_file(g_aot.cache_path);
}

void lemu_aot_get_stats(LemuAotStats *out)
{
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->enabled = lemu_aot_is_enabled();
    out->mode = g_aot.mode;
    out->loaded_entries = g_aot.hdr ? g_aot.hdr->entry_count : 0;
    out->hits = __atomic_load_n(&g_aot.stat_hits, __ATOMIC_RELAXED);
    out->misses = __atomic_load_n(&g_aot.stat_misses, __ATOMIC_RELAXED);
    out->recorded = __atomic_load_n(&g_aot.stat_recorded, __ATOMIC_RELAXED);
    out->skipped = __atomic_load_n(&g_aot.stat_skipped, __ATOMIC_RELAXED);
    out->reloc_fail = __atomic_load_n(&g_aot.stat_reloc_fail, __ATOMIC_RELAXED);
    snprintf(out->cache_path, sizeof(out->cache_path), "%s", g_aot.cache_path);
}

void lemu_aot_shutdown(void)
{
    if (!g_aot.initialized) {
        return;
    }

    if (g_aot.mode == LEMU_AOT_MODE_RECORD || g_aot.mode == LEMU_AOT_MODE_HYBRID) {
        if (g_aot.rec_entry_count > 0) {
            lemu_save_cache_file(g_aot.cache_path);
        }
    }

    if (g_aot.print_stats) {
        uint64_t hits = __atomic_load_n(&g_aot.stat_hits, __ATOMIC_RELAXED);
        uint64_t misses = __atomic_load_n(&g_aot.stat_misses, __ATOMIC_RELAXED);
        uint64_t total = hits + misses;
        double rate = total ? (100.0 * (double)hits / (double)total) : 0.0;
        fprintf(stderr,
                "[lemu-aot] stats: hits=%llu misses=%llu hit_rate=%.2f%% "
                "recorded=%llu skipped=%llu reloc_fail=%llu\n",
                (unsigned long long)hits,
                (unsigned long long)misses,
                rate,
                (unsigned long long)__atomic_load_n(&g_aot.stat_recorded, __ATOMIC_RELAXED),
                (unsigned long long)__atomic_load_n(&g_aot.stat_skipped, __ATOMIC_RELAXED),
                (unsigned long long)__atomic_load_n(&g_aot.stat_reloc_fail, __ATOMIC_RELAXED));
    }

    if (g_aot.profile_fp) {
        fclose(g_aot.profile_fp);
        g_aot.profile_fp = NULL;
    }

    if (g_aot.mmap_base && g_aot.mmap_base != MAP_FAILED) {
        munmap(g_aot.mmap_base, g_aot.mmap_size);
        g_aot.mmap_base = NULL;
        g_aot.mmap_size = 0;
        g_aot.hdr = NULL;
        g_aot.entries = NULL;
        g_aot.buckets = NULL;
        g_aot.relocs = NULL;
        g_aot.blob = NULL;
    }

    free(g_aot.rec_entries);
    free(g_aot.rec_relocs);
    free(g_aot.rec_blob);
    free(g_aot.rec_seen);
    g_aot.rec_entries = NULL;
    g_aot.rec_relocs = NULL;
    g_aot.rec_blob = NULL;
    g_aot.rec_seen = NULL;
    g_aot.rec_entry_count = 0;
    g_aot.rec_entry_cap = 0;
    g_aot.rec_reloc_count = 0;
    g_aot.rec_reloc_cap = 0;
    g_aot.rec_blob_size = 0;
    g_aot.rec_blob_cap = 0;
    g_aot.rec_seen_cap = 0;
    g_lemu_aot_enabled = false;
    g_lemu_aot_recording = false;
    g_aot.initialized = false;
}

void lemu_aot_begin_tb(const void *code_buf_rw, const void *tb_ptr)
{
    if (!lemu_aot_is_recording()) {
        tls_rec.active = false;
        return;
    }
    tls_rec.active = true;
    tls_rec.uncacheable = false;
    tls_rec.code_buf_rw = (const uint8_t *)code_buf_rw;
    tls_rec.tb_ptr = tb_ptr;
    tls_rec.reloc_count = 0;
}

void lemu_aot_mark_uncacheable(void)
{
    if (tls_rec.active) {
        tls_rec.uncacheable = true;
    }
}

void lemu_aot_record_reloc(const void *patch_rw,
                           LemuRelocType reloc_type,
                           LemuRelocSymKind sym_kind,
                           uint8_t reg_id,
                           const void *target_addr,
                           uint64_t addend)
{
    if (!tls_rec.active || tls_rec.uncacheable) {
        return;
    }

    if (tls_rec.reloc_count >= LEMU_AOT_MAX_RELOCS) {
        tls_rec.uncacheable = true;
        return;
    }

    ptrdiff_t off = (const uint8_t *)patch_rw - tls_rec.code_buf_rw;
    if (off < 0 || off > 65536) {
        tls_rec.uncacheable = true;
        return;
    }

    int64_t sym_off = 0;
    if (sym_kind == LEMU_SYM_HELPER_OFF) {
        if (!target_addr || !lemu_addr_in_main_binary(target_addr)) {
            tls_rec.uncacheable = true;
            return;
        }
        sym_off = (intptr_t)target_addr - (intptr_t)g_aot.code_anchor;
    }

    LemuAotReloc *r = &tls_rec.relocs[tls_rec.reloc_count++];
    r->code_offset = (uint32_t)off;
    r->reloc_type = (uint8_t)reloc_type;
    r->sym_kind = (uint8_t)sym_kind;
    r->reg_id = reg_id;
    r->reserved = 0;
    r->sym_offset = sym_off;
    r->addend = addend;
}

/*
 * Patch a single relocation site in code_rw (using code_rx for PC-relative math).
 * Supports both x86_64 and AArch64 host instruction encodings.
 */
bool lemu_aot_apply_reloc_single(uint8_t *code_rw,
                                 const uint8_t *code_rx,
                                 size_t code_size,
                                 const LemuAotReloc *r,
                                 uintptr_t resolved_target)
{
    uint32_t off = r->code_offset;

    switch ((LemuRelocType)r->reloc_type) {
    case LEMU_RELOC_X86_REL32: {
        if ((size_t)off + 4 > code_size) {
            return false;
        }
        uintptr_t next_rip = (uintptr_t)(code_rx + off + 4);
        intptr_t disp = (intptr_t)resolved_target - (intptr_t)next_rip;
        if (disp < INT32_MIN || disp > INT32_MAX) {
            return false;
        }
        int32_t d32 = (int32_t)disp;
        memcpy(code_rw + off, &d32, 4);
        return true;
    }

    case LEMU_RELOC_X86_ABS64: {
        if ((size_t)off + 8 > code_size) {
            return false;
        }
        uint64_t val = (uint64_t)resolved_target;
        memcpy(code_rw + off, &val, 8);
        return true;
    }

    case LEMU_RELOC_ARM64_BRANCH26:
    case LEMU_RELOC_ARM64_CALL26: {
        if ((size_t)off + 4 > code_size || (off & 3) != 0) {
            return false;
        }
        uintptr_t pc = (uintptr_t)(code_rx + off);
        intptr_t diff = (intptr_t)resolved_target - (intptr_t)pc;
        if ((diff & 3) != 0) {
            return false;
        }
        intptr_t imm26 = diff >> 2;
        if (imm26 < -(1 << 25) || imm26 >= (1 << 25)) {
            return false;
        }
        uint32_t op = ((LemuRelocType)r->reloc_type == LEMU_RELOC_ARM64_CALL26)
                      ? 0x94000000U /* BL */
                      : 0x14000000U; /* B */
        uint32_t insn = op | ((uint32_t)imm26 & 0x03ffffffU);
        memcpy(code_rw + off, &insn, 4);
        return true;
    }

    case LEMU_RELOC_ARM64_MOV64: {
        /* 4-instruction sequence: MOVZ Xd, #imm0; MOVK Xd, #imm1, lsl 16; ... */
        if ((size_t)off + 16 > code_size || (off & 3) != 0 || r->reg_id > 30) {
            return false;
        }
        uint64_t val = (uint64_t)resolved_target;
        uint32_t rd = (uint32_t)r->reg_id & 0x1fU;
        uint32_t insns[4];
        insns[0] = 0xd2800000U | (0U << 21) | (((uint32_t)(val >> 0)  & 0xffffU) << 5) | rd;
        insns[1] = 0xf2800000U | (1U << 21) | (((uint32_t)(val >> 16) & 0xffffU) << 5) | rd;
        insns[2] = 0xf2800000U | (2U << 21) | (((uint32_t)(val >> 32) & 0xffffU) << 5) | rd;
        insns[3] = 0xf2800000U | (3U << 21) | (((uint32_t)(val >> 48) & 0xffffU) << 5) | rd;
        memcpy(code_rw + off, insns, sizeof(insns));
        return true;
    }

    default:
        return false;
    }
}

void lemu_aot_record_tb(const TranslationBlock *tb,
                        uint64_t pc,
                        uint64_t phys_pc,
                        const void *host_pc,
                        const void *code_buf_rw,
                        uint32_t code_size,
                        uint32_t search_size)
{
    if (!tls_rec.active) {
        return;
    }
    tls_rec.active = false;

    if (tls_rec.uncacheable || !host_pc || tb->size == 0 || tb->size > 4096 ||
        (tb->cflags & (CF_SINGLE_STEP | CF_BP_PAGE))) {
        __atomic_fetch_add(&g_aot.stat_skipped, 1, __ATOMIC_RELAXED);
        return;
    }

    uint64_t hlo, hhi;
    lemu_aot_hash128(host_pc, tb->size, &hlo, &hhi);
    uint64_t pkey = lemu_prefix_key(phys_pc, tb->flags, tb->cflags, tb->cs_base, host_pc);
    uint64_t dedup_key = splitmix64(hlo ^ pkey ^ ((uint64_t)tb->size << 32));

    pthread_mutex_lock(&g_aot.rec_lock);

    if (!lemu_rec_seen_insert(dedup_key)) {
        pthread_mutex_unlock(&g_aot.rec_lock);
        return;
    }

    size_t blob_chunk = (size_t)code_size + (size_t)search_size;
    if (!lemu_rec_ensure_caps(1, tls_rec.reloc_count, blob_chunk)) {
        pthread_mutex_unlock(&g_aot.rec_lock);
        __atomic_fetch_add(&g_aot.stat_skipped, 1, __ATOMIC_RELAXED);
        return;
    }

    LemuAotEntry *e = &g_aot.rec_entries[g_aot.rec_entry_count++];
    memset(e, 0, sizeof(*e));
    e->guest_hash_lo = hlo;
    e->guest_hash_hi = hhi;
    e->prefix_key = pkey;
    e->cs_base = tb->cs_base;
    e->pc_if_not_pcrel = (tb->cflags & CF_PCREL) ? 0 : pc;
    e->flags = tb->flags;
    e->cflags = tb->cflags;
    e->guest_size = tb->size;
    e->icount = tb->icount;
    e->jmp_reset_offset[0] = tb->jmp_reset_offset[0];
    e->jmp_reset_offset[1] = tb->jmp_reset_offset[1];
    e->jmp_insn_offset[0] = tb->jmp_insn_offset[0];
    e->jmp_insn_offset[1] = tb->jmp_insn_offset[1];
    e->code_offset = (uint32_t)g_aot.rec_blob_size;
    e->code_size = code_size;
    e->search_size = search_size;
    e->reloc_index = (uint32_t)g_aot.rec_reloc_count;
    e->reloc_count = tls_rec.reloc_count;

    if (tls_rec.reloc_count > 0) {
        memcpy(&g_aot.rec_relocs[g_aot.rec_reloc_count],
               tls_rec.relocs,
               tls_rec.reloc_count * sizeof(LemuAotReloc));
        g_aot.rec_reloc_count += tls_rec.reloc_count;
    }

    memcpy(g_aot.rec_blob + g_aot.rec_blob_size, code_buf_rw, blob_chunk);
    g_aot.rec_blob_size += blob_chunk;

    if (g_aot.profile_fp && tb->size <= 512) {
        const uint8_t *gb = (const uint8_t *)host_pc;
        fprintf(g_aot.profile_fp,
                "{\"hash_lo\":\"%016llx\",\"hash_hi\":\"%016llx\","
                "\"guest_arch\":%u,\"guest_size\":%u,\"flags\":%u,"
                "\"pc\":\"0x%016llx\",\"bytes\":\"",
                (unsigned long long)hlo, (unsigned long long)hhi,
                (unsigned)lemu_guest_arch(), (unsigned)tb->size,
                (unsigned)tb->flags, (unsigned long long)pc);
        for (uint16_t bi = 0; bi < tb->size; bi++) {
            fprintf(g_aot.profile_fp, "%02x", gb[bi]);
        }
        fprintf(g_aot.profile_fp, "\"}\n");
    }

    pthread_mutex_unlock(&g_aot.rec_lock);
    __atomic_fetch_add(&g_aot.stat_recorded, 1, __ATOMIC_RELAXED);
}

bool lemu_aot_lookup_and_emit(TranslationBlock *tb,
                              uint64_t pc,
                              uint64_t phys_pc,
                              const void *host_pc,
                              void *code_buf_rw,
                              const void *code_buf_rx,
                              size_t max_buf_size,
                              int *out_code_size,
                              int *out_search_size,
                              uint64_t *out_hash_lo,
                              uint64_t *out_hash_hi)
{
    if (!g_aot.initialized || !g_aot.hdr || !host_pc ||
        (tb->cflags & (CF_SINGLE_STEP | CF_BP_PAGE))) {
        return false;
    }

    uint64_t pkey = lemu_prefix_key(phys_pc, tb->flags, tb->cflags, tb->cs_base, host_pc);
    uint32_t mask = g_aot.hdr->bucket_count - 1;
    uint32_t slot = (uint32_t)(pkey & mask);
    uint64_t expect_pc = (tb->cflags & CF_PCREL) ? 0 : pc;

    const LemuAotEntry *match = NULL;

    for (uint32_t probe = 0; probe < g_aot.hdr->bucket_count; probe++) {
        const LemuAotBucket *b = &g_aot.buckets[slot];
        if (b->entry_idx == UINT32_MAX) {
            break;
        }
        if (b->prefix_key == pkey && b->entry_idx < g_aot.hdr->entry_count) {
            const LemuAotEntry *e = &g_aot.entries[b->entry_idx];
            if (e->flags == tb->flags &&
                e->cflags == tb->cflags &&
                e->cs_base == tb->cs_base &&
                e->pc_if_not_pcrel == expect_pc &&
                e->guest_size > 0 &&
                ((phys_pc & 0xfffULL) + e->guest_size) <= 4096ULL) {
                uint64_t hlo, hhi;
                lemu_aot_hash128(host_pc, e->guest_size, &hlo, &hhi);
                if (hlo == e->guest_hash_lo && hhi == e->guest_hash_hi) {
                    match = e;
                    break;
                }
            }
        }
        slot = (slot + 1) & mask;
    }

    if (!match) {
        __atomic_fetch_add(&g_aot.stat_misses, 1, __ATOMIC_RELAXED);
        return false;
    }

    size_t total_copy = (size_t)match->code_size + (size_t)match->search_size;
    if (total_copy > max_buf_size ||
        (uint64_t)match->code_offset > g_aot.hdr->blob_size ||
        total_copy > g_aot.hdr->blob_size - (uint64_t)match->code_offset ||
        (uint64_t)match->reloc_index > g_aot.hdr->reloc_count ||
        (uint64_t)match->reloc_count > g_aot.hdr->reloc_count - (uint64_t)match->reloc_index) {
        __atomic_fetch_add(&g_aot.stat_misses, 1, __ATOMIC_RELAXED);
        return false;
    }

    /* Copy precompiled host native machine code + unwind search table */
    memcpy(code_buf_rw, g_aot.blob + match->code_offset, total_copy);

    /* Apply host-address relocations */
    for (uint32_t i = 0; i < match->reloc_count; i++) {
        const LemuAotReloc *r = &g_aot.relocs[match->reloc_index + i];
        uintptr_t target = 0;

        switch ((LemuRelocSymKind)r->sym_kind) {
        case LEMU_SYM_HELPER_OFF:
            target = (uintptr_t)((intptr_t)g_aot.code_anchor + r->sym_offset);
            break;
        case LEMU_SYM_TB_PTR:
            target = (uintptr_t)tb | (uintptr_t)r->addend;
            break;
        case LEMU_SYM_EPILOGUE:
            if (!g_aot.epilogue_rx) {
                __atomic_fetch_add(&g_aot.stat_reloc_fail, 1, __ATOMIC_RELAXED);
                return false;
            }
            target = (uintptr_t)g_aot.epilogue_rx;
            break;
        case LEMU_SYM_TB_RET:
            if (!g_aot.tb_ret_rx) {
                __atomic_fetch_add(&g_aot.stat_reloc_fail, 1, __ATOMIC_RELAXED);
                return false;
            }
            target = (uintptr_t)g_aot.tb_ret_rx;
            break;
        default:
            __atomic_fetch_add(&g_aot.stat_reloc_fail, 1, __ATOMIC_RELAXED);
            return false;
        }

        if (!lemu_aot_apply_reloc_single((uint8_t *)code_buf_rw,
                                         (const uint8_t *)code_buf_rx,
                                         match->code_size,
                                         r,
                                         target)) {
            __atomic_fetch_add(&g_aot.stat_reloc_fail, 1, __ATOMIC_RELAXED);
            return false;
        }
    }

    /* Restore TB metadata */
    tb->size = match->guest_size;
    tb->icount = match->icount;
    tb->jmp_reset_offset[0] = match->jmp_reset_offset[0];
    tb->jmp_reset_offset[1] = match->jmp_reset_offset[1];
    tb->jmp_insn_offset[0] = match->jmp_insn_offset[0];
    tb->jmp_insn_offset[1] = match->jmp_insn_offset[1];

    *out_code_size = (int)match->code_size;
    *out_search_size = (int)match->search_size;
    if (out_hash_lo) *out_hash_lo = match->guest_hash_lo;
    if (out_hash_hi) *out_hash_hi = match->guest_hash_hi;

    __atomic_fetch_add(&g_aot.stat_hits, 1, __ATOMIC_RELAXED);
    return true;
}
