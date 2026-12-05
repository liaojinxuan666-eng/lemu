/*
 * LEMU AOT (Ahead-Of-Time) Persistent TranslationBlock Cache
 *
 * Cross-architecture high-performance TCG cache for qemu-system
 * supporting both x86_64 and AArch64 hosts.
 *
 * Copyright (c) 2026 LEMU Project
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#ifndef EXEC_LEMU_AOT_H
#define EXEC_LEMU_AOT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Forward declarations to keep header lightweight */
typedef struct TranslationBlock TranslationBlock;

#define LEMU_AOT_MAGIC         0x31544F41554D454CULL /* "LEMUAOT1" */
#define LEMU_VERSION           "1.5.0"
#define LEMU_AOT_VERSION       1
#define LEMU_AOT_MAX_RELOCS    64

/* Host / Guest architecture identifiers */
typedef enum LemuArchId {
    LEMU_ARCH_UNKNOWN = 0,
    LEMU_ARCH_X86_64  = 1,
    LEMU_ARCH_AARCH64 = 2,
    LEMU_ARCH_RISCV64 = 3,
} LemuArchId;

/* Operating mode selected via LEMU_AOT_MODE */
typedef enum LemuAotMode {
    LEMU_AOT_MODE_OFF    = 0,
    LEMU_AOT_MODE_LOAD   = 1, /* Read-only AOT cache lookup */
    LEMU_AOT_MODE_RECORD = 2, /* Record newly translated TBs to disk */
    LEMU_AOT_MODE_HYBRID = 3, /* Load existing cache + record misses */
} LemuAotMode;

/* Relocation symbol classes */
typedef enum LemuRelocSymKind {
    LEMU_SYM_NONE       = 0,
    LEMU_SYM_HELPER_OFF = 1, /* Offset from binary code anchor (&lemu_aot_init) */
    LEMU_SYM_TB_PTR     = 2, /* (uintptr_t)tb | addend (e.g. exit_tb index 0..3) */
    LEMU_SYM_EPILOGUE   = 3, /* tcg_code_gen_epilogue */
    LEMU_SYM_TB_RET     = 4, /* tb_ret_addr */
} LemuRelocSymKind;

/* Architecture-specific instruction patch types */
typedef enum LemuRelocType {
    LEMU_RELOC_NONE           = 0,
    LEMU_RELOC_X86_REL32      = 1, /* 4-byte PC-relative disp (E8/E9) */
    LEMU_RELOC_X86_ABS64      = 2, /* 8-byte absolute imm64 (48 B8 imm64) */
    LEMU_RELOC_ARM64_BRANCH26 = 3, /* AArch64 B imm26 */
    LEMU_RELOC_ARM64_CALL26   = 4, /* AArch64 BL imm26 */
    LEMU_RELOC_ARM64_MOV64    = 5, /* AArch64 4-insn MOVZ/MOVK/MOVK/MOVK */
} LemuRelocType;

/* On-disk relocation record (24 bytes) */
typedef struct LemuAotReloc {
    uint32_t code_offset; /* Byte offset inside TB native code */
    uint8_t  reloc_type;  /* LemuRelocType */
    uint8_t  sym_kind;    /* LemuRelocSymKind */
    uint8_t  reg_id;      /* Target register (for ARM64_MOV64) */
    uint8_t  reserved;
    int64_t  sym_offset;  /* Helper offset from code anchor, or 0 */
    uint64_t addend;      /* Additional addend (e.g. exit_tb index) */
} LemuAotReloc;

/* On-disk TB metadata entry (88 bytes) */
typedef struct LemuAotEntry {
    /* Content-addressed lookup key */
    uint64_t guest_hash_lo;
    uint64_t guest_hash_hi;
    uint64_t prefix_key;       /* Fast bucket hash: (page_off, flags, cflags, first8) */
    uint64_t cs_base;
    uint64_t pc_if_not_pcrel;  /* 0 when CF_PCREL is set */
    uint32_t flags;
    uint32_t cflags;
    uint16_t guest_size;       /* tb->size */
    uint16_t icount;           /* tb->icount */
    uint16_t jmp_reset_offset[2];
    uint16_t jmp_insn_offset[2];

    /* Native code + search/unwind data layout in blob */
    uint32_t code_offset;      /* Offset in code_blob */
    uint32_t code_size;        /* tb->tc.size */
    uint32_t search_size;      /* encode_search() bytes right after code */
    uint32_t reloc_index;      /* First index in reloc_table */
    uint32_t reloc_count;      /* Number of relocations */
    uint32_t reserved;
} LemuAotEntry;

/* On-disk file header (88 bytes) */
typedef struct LemuAotHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t host_arch;
    uint32_t guest_arch;
    uint32_t flags;
    uint64_t binary_fingerprint;
    uint32_t entry_count;
    uint32_t reloc_count;
    uint32_t bucket_count;     /* Power-of-2 open-addressing index size */
    uint32_t reserved;
    uint64_t entries_offset;
    uint64_t buckets_offset;
    uint64_t relocs_offset;
    uint64_t blob_offset;
    uint64_t blob_size;
} LemuAotHeader;

_Static_assert(sizeof(LemuAotHeader) == 88, "LemuAotHeader size mismatch");
_Static_assert(sizeof(LemuAotEntry) == 88, "LemuAotEntry size mismatch");

/* Bucket entry in the on-disk open-addressing index */
typedef struct LemuAotBucket {
    uint64_t prefix_key;
    uint32_t entry_idx; /* UINT32_MAX means empty */
    uint32_t next_idx;  /* Chaining index in entry_next or UINT32_MAX */
} LemuAotBucket;

/* Live telemetry snapshot */
typedef struct LemuAotStats {
    bool enabled;
    LemuAotMode mode;
    uint32_t loaded_entries;
    uint64_t hits;
    uint64_t misses;
    uint64_t recorded;
    uint64_t skipped;
    uint64_t reloc_fail;
    char cache_path[1024];
} LemuAotStats;

/* Runtime lifecycle */
void lemu_aot_init(void);
void lemu_aot_shutdown(void);
bool lemu_aot_flush(void);
void lemu_aot_get_stats(LemuAotStats *out);
void lemu_aot_set_runtime_anchors(const void *epilogue, const void *tb_ret);

/* Zero-cost inline mode queries (single predicted-not-taken branch when OFF) */
extern bool g_lemu_aot_enabled;
extern bool g_lemu_aot_recording;

static inline bool lemu_aot_is_enabled(void)
{
    return __builtin_expect(g_lemu_aot_enabled, 0);
}

static inline bool lemu_aot_is_recording(void)
{
    return __builtin_expect(g_lemu_aot_recording, 0);
}

/* Per-thread TB recording hooks (called from tcg_out_* and translate-all.c) */
void lemu_aot_begin_tb(const void *code_buf_rw, const void *tb_ptr);
void lemu_aot_mark_uncacheable(void);
void lemu_aot_record_reloc(const void *patch_rw,
                           LemuRelocType reloc_type,
                           LemuRelocSymKind sym_kind,
                           uint8_t reg_id,
                           const void *target_addr,
                           uint64_t addend);

/* Called after successful TCG compilation in tb_gen_code() */
void lemu_aot_record_tb(const TranslationBlock *tb,
                        uint64_t pc,
                        uint64_t phys_pc,
                        const void *host_pc,
                        const void *code_buf_rw,
                        uint32_t code_size,
                        uint32_t search_size);

/*
 * Fast-path lookup & emit called in tb_gen_code() before setjmp_gen_code().
 * Returns true on AOT hit (code + search_data written and relocated).
 */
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
                              uint64_t *out_hash_hi);

/* Low-level relocation helper exposed for unit testing */
bool lemu_aot_apply_reloc_single(uint8_t *code_rw,
                                 const uint8_t *code_rx,
                                 size_t code_size,
                                 const LemuAotReloc *r,
                                 uintptr_t resolved_target);

/* Fast 128-bit content hash exposed for unit testing */
void lemu_aot_hash128(const void *data, size_t len,
                      uint64_t *out_lo, uint64_t *out_hi);

#endif /* EXEC_LEMU_AOT_H */
