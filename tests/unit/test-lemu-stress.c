/*
 * LEMU v1.5.0 Stability, Concurrency & Fuzz Stress Test Suite
 *
 * Tests:
 *  1. 8-thread MTTCG concurrent recording (4,000 unique TBs) + mid-run flush
 *  2. 8-thread lock-free concurrent AOT lookup & relocation verification
 *  3. Corrupted / truncated / malicious .lemu-aot file resilience
 *  4. Relocation boundary stress (x86_64 +/-2GB, AArch64 +/-128MB, misalignment, OOB)
 *  5. Invalid / corrupted lemu-native.so resilience
 */

#define _GNU_SOURCE
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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

#include "exec/lemu-aot.h"
#include "exec/lemu-native.h"

#define NUM_THREADS     8
#define TBS_PER_THREAD  500

static uint8_t g_sim_rx[4096];

static void dummy_helper(void)
{
    volatile int x = 7;
    (void)x;
}

typedef struct ThreadArg {
    int tid;
    int hits;
} ThreadArg;

static void make_guest_bytes(int tid, int idx, uint8_t out[16])
{
    uint64_t a = 0x1122334455667788ULL ^ ((uint64_t)tid << 40) ^ (uint64_t)idx;
    uint64_t b = 0x8877665544332211ULL + ((uint64_t)idx * 0x9e3779b9ULL) + (uint64_t)tid;
    memcpy(out, &a, 8);
    memcpy(out + 8, &b, 8);
}

static void *worker_record(void *arg)
{
    ThreadArg *ta = (ThreadArg *)arg;
    uint8_t guest[16];
    uint8_t jit[48];
    memset(jit, 0x90, sizeof(jit));
    jit[0] = 0xe8;
    jit[5] = 0x48;
    jit[6] = 0xb8;
    jit[15] = 0xe9;

    for (int i = 0; i < TBS_PER_THREAD; i++) {
        make_guest_bytes(ta->tid, i, guest);
        TranslationBlock tb;
        memset(&tb, 0, sizeof(tb));
        tb.pc = 0x400000ULL + (uint64_t)(ta->tid * 0x10000 + i * 16);
        tb.flags = 0x1;
        tb.cflags = CF_PCREL | 4;
        tb.size = 16;
        tb.icount = 4;
        tb.jmp_reset_offset[0] = tb.jmp_reset_offset[1] = 0xffff;
        tb.jmp_insn_offset[0] = tb.jmp_insn_offset[1] = 0xffff;

        lemu_aot_begin_tb(jit, &tb);
        lemu_aot_record_reloc(jit + 1, LEMU_RELOC_X86_REL32,
                              LEMU_SYM_HELPER_OFF, 0, (const void *)&dummy_helper, 0);
        lemu_aot_record_reloc(jit + 7, LEMU_RELOC_X86_ABS64,
                              LEMU_SYM_TB_PTR, 0, NULL, (uint64_t)(i & 3));
        lemu_aot_record_reloc(jit + 16, LEMU_RELOC_X86_REL32,
                              LEMU_SYM_TB_RET, 0, NULL, 0);
        uint64_t phys = 0x100000ULL + (uint64_t)((i * 16) & 0xfe0);
        lemu_aot_record_tb(&tb, tb.pc, phys, guest, jit, 32, 8);

        if (i == TBS_PER_THREAD / 2 && ta->tid == 0) {
            assert(lemu_aot_flush());
        }
    }
    return NULL;
}

static void *worker_lookup(void *arg)
{
    ThreadArg *ta = (ThreadArg *)arg;
    uint8_t guest[16];
    uint8_t out_rw[64];
    int hits = 0;

    for (int i = 0; i < TBS_PER_THREAD; i++) {
        make_guest_bytes(ta->tid, i, guest);
        TranslationBlock tb;
        memset(&tb, 0, sizeof(tb));
        tb.flags = 0x1;
        tb.cflags = CF_PCREL | 4;

        uint64_t phys = 0x100000ULL + (uint64_t)((i * 16) & 0xfe0);
        int csz = 0, ssz = 0;
        if (lemu_aot_lookup_and_emit(&tb, 0x99990000ULL, phys, guest,
                                     out_rw, g_sim_rx, sizeof(out_rw),
                                     &csz, &ssz, NULL, NULL)) {
            assert(csz == 32 && ssz == 8 && tb.size == 16 && tb.icount == 4);
            uint64_t patched_tb = 0;
            memcpy(&patched_tb, out_rw + 7, 8);
            assert(patched_tb == ((uintptr_t)&tb | (uint64_t)(i & 3)));
            hits++;
        }
    }
    ta->hits = hits;
    return NULL;
}

static void test_mttcg_concurrency(void)
{
    const char *path = "/tmp/lemu_stress_mttcg.lemu-aot";
    unlink(path);

    lemu_aot_set_runtime_anchors(g_sim_rx + 256, g_sim_rx + 512);
    setenv("LEMU_AOT_FILE", path, 1);
    setenv("LEMU_AOT_MODE", "record", 1);
    setenv("LEMU_AOT_STATS", "0", 1);
    lemu_aot_init();

    pthread_t th[NUM_THREADS];
    ThreadArg args[NUM_THREADS];
    for (int t = 0; t < NUM_THREADS; t++) {
        args[t].tid = t;
        args[t].hits = 0;
        assert(pthread_create(&th[t], NULL, worker_record, &args[t]) == 0);
    }
    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(th[t], NULL);
    }
    lemu_aot_shutdown();

    /* Reload and hammer concurrently with 8 reader threads */
    setenv("LEMU_AOT_MODE", "load", 1);
    lemu_aot_init();

    int total_hits = 0;
    for (int t = 0; t < NUM_THREADS; t++) {
        args[t].tid = t;
        args[t].hits = 0;
        assert(pthread_create(&th[t], NULL, worker_lookup, &args[t]) == 0);
    }
    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(th[t], NULL);
        total_hits += args[t].hits;
    }
    assert(total_hits == NUM_THREADS * TBS_PER_THREAD);

    lemu_aot_shutdown();
    unlink(path);
    printf("[PASS] test_mttcg_concurrency (8 threads, %d TBs, 100%% hit)\n", total_hits);
}

static void test_corrupt_files_and_fuzz(void)
{
    const char *path = "/tmp/lemu_stress_corrupt.lemu-aot";

    /* 1. Truncated file */
    FILE *fp = fopen(path, "wb");
    assert(fp != NULL);
    const char *tiny = "LEMUAOT1";
    fwrite(tiny, 1, 8, fp);
    fclose(fp);
    setenv("LEMU_AOT_FILE", path, 1);
    setenv("LEMU_AOT_MODE", "load", 1);
    lemu_aot_init();
    lemu_aot_shutdown();

    /* 2. Valid header magic but malicious huge offsets (overflow test) */
    LemuAotHeader bad;
    memset(&bad, 0, sizeof(bad));
    bad.magic = LEMU_AOT_MAGIC;
    bad.version = LEMU_AOT_VERSION;
    bad.host_arch = LEMU_ARCH_X86_64;
    bad.guest_arch = LEMU_ARCH_AARCH64;
    bad.bucket_count = 1024;
    bad.entry_count = 1000000;
    bad.entries_offset = UINT64_MAX - 16;
    fp = fopen(path, "wb");
    assert(fp != NULL);
    fwrite(&bad, sizeof(bad), 1, fp);
    fclose(fp);
    setenv("LEMU_AOT_RELAX_FP", "1", 1);
    lemu_aot_init();
    lemu_aot_shutdown();
    unsetenv("LEMU_AOT_RELAX_FP");
    unlink(path);

    /* 3. Invalid lemu-native.so resilience */
    const char *bad_so = "/tmp/lemu_stress_bad.so";
    fp = fopen(bad_so, "wb");
    assert(fp != NULL);
    fwrite("not-an-elf-shared-object", 1, 24, fp);
    fclose(fp);
    setenv("LEMU_NATIVE_SO", bad_so, 1);
    lemu_native_init();
    assert(!lemu_native_is_enabled());
    lemu_native_shutdown();
    unsetenv("LEMU_NATIVE_SO");
    unlink(bad_so);

    printf("[PASS] test_corrupt_files_and_fuzz\n");
}

static void test_reloc_boundaries(void)
{
    uint8_t buf[64];
    const uint8_t *rx = (const uint8_t *)0x100000000ULL;

    /* x86_64 REL32 out-of-range (> +2GB) must return false */
    LemuAotReloc r = { .code_offset = 0, .reloc_type = LEMU_RELOC_X86_REL32 };
    assert(!lemu_aot_apply_reloc_single(buf, rx, sizeof(buf), &r, (uintptr_t)(rx + 0x90000000ULL)));
    /* Buffer OOB must return false */
    r.code_offset = 62;
    assert(!lemu_aot_apply_reloc_single(buf, rx, sizeof(buf), &r, (uintptr_t)(rx + 16)));

    /* AArch64 BRANCH26 misaligned target must return false */
    r.code_offset = 0;
    r.reloc_type = LEMU_RELOC_ARM64_BRANCH26;
    assert(!lemu_aot_apply_reloc_single(buf, rx, sizeof(buf), &r, (uintptr_t)(rx + 5)));
    /* AArch64 BRANCH26 out-of-range (> 128MB) must return false */
    assert(!lemu_aot_apply_reloc_single(buf, rx, sizeof(buf), &r, (uintptr_t)(rx + 0x10000000ULL)));
    /* AArch64 MOV64 invalid reg_id=31 must return false */
    r.reloc_type = LEMU_RELOC_ARM64_MOV64;
    r.reg_id = 31;
    assert(!lemu_aot_apply_reloc_single(buf, rx, sizeof(buf), &r, 0x12345678ULL));

    printf("[PASS] test_reloc_boundaries\n");
}

int main(void)
{
    test_mttcg_concurrency();
    test_corrupt_files_and_fuzz();
    test_reloc_boundaries();
    printf("ALL LEMU v1.5.0 STABILITY & STRESS TESTS PASSED!\n");
    return 0;
}
