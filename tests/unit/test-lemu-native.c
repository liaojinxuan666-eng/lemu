/*
 * End-to-end test for LEMU Tier-2 Hardware Native-ization:
 *  1. Records real AArch64 Guest machine code via LEMU_NATIVE_PROFILE
 *  2. Invokes docker/lemu-nativeize.py to lift & compile hardware-native .so
 *     with gcc -O3 -march=native -shared -fPIC
 *  3. dlopen()s the compiled .so via lemu_native_init(), dispatches through
 *     lemu_native_dispatch_view(), and verifies bit-exact Guest register output
 */

#define _GNU_SOURCE
#include <assert.h>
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

int main(int argc, char **argv)
{
    const char *so_path = (argc > 1) ? argv[1] : "../../test-lemu-native.so";
    const char *prof_path = "/tmp/lemu_native_e2e.prof";
    const char *aot_path = "/tmp/lemu_native_e2e.lemu-aot";
    unlink(prof_path);
    unlink(aot_path);
    unlink(so_path);

    /*
     * Real AArch64 basic block:
     *   0: movz x0, #100         (0xd2800c80)
     *   1: movz x1, #23          (0xd28002e1)
     *   2: add  x2, x0, x1, lsl #1 (0x8b010402)  -> x2 = 100 + (23 << 1) = 146
     *   3: movz x3, #0x55        (0xd2800aa3)
     *   4: eor  x0, x2, x3       (0xca030040)    -> x0 = 146 ^ 0x55 = 199 (0xc7)
     *   5: ret  x30              (0xd65f03c0)    -> pc = x30
     */
    uint32_t arm64_block[6] = {
        0xd2800c80U,
        0xd28002e1U,
        0x8b010402U,
        0xd2800aa3U,
        0xca030040U,
        0xd65f03c0U,
    };

    /* Phase 1: Record TB + export hot profile */
    setenv("LEMU_AOT_FILE", aot_path, 1);
    setenv("LEMU_AOT_MODE", "record", 1);
    setenv("LEMU_NATIVE_PROFILE", prof_path, 1);
    setenv("LEMU_AOT_STATS", "1", 1);
    lemu_aot_init();

    uint8_t dummy_jit[32];
    memset(dummy_jit, 0x90, sizeof(dummy_jit));
    TranslationBlock tb;
    memset(&tb, 0, sizeof(tb));
    tb.pc = 0x400000ULL;
    tb.flags = 0x10;
    tb.cflags = CF_PCREL | 6;
    tb.size = sizeof(arm64_block);
    tb.icount = 6;
    tb.jmp_reset_offset[0] = 0xffff;
    tb.jmp_reset_offset[1] = 0xffff;
    tb.jmp_insn_offset[0] = 0xffff;
    tb.jmp_insn_offset[1] = 0xffff;

    lemu_aot_begin_tb(dummy_jit, &tb);
    lemu_aot_record_tb(&tb, tb.pc, 0x00100000ULL, arm64_block, dummy_jit, 16, 4);
    lemu_aot_shutdown();

    /* Phase 2: Invoke offline native-izer (lifts AArch64 -> C -> gcc -O3 -march=native .so) */
    char cmd[512];
    snprintf(cmd, sizeof(cmd),
             "python3 docker/lemu-nativeize.py --profile %s --out %s --include-dir include",
             prof_path, so_path);
    int rc = system(cmd);
    assert(rc == 0);

    /* Phase 3: Load hardware-native .so and dispatch Guest CPU state */
    setenv("LEMU_NATIVE_SO", so_path, 1);
    lemu_native_init();
    assert(lemu_native_is_enabled());

    uint64_t hlo, hhi;
    lemu_aot_hash128(arm64_block, sizeof(arm64_block), &hlo, &hhi);
    LemuNativeFn fn = lemu_native_lookup(hlo, hhi, tb.flags, tb.size);
    assert(fn != NULL);

    uint64_t gprs[32];
    memset(gprs, 0, sizeof(gprs));
    gprs[30] = 0xdeadbeef00001234ULL; /* LR (X30) */
    uint64_t pc = 0x400000ULL;

    LemuNativeCpuView view = {
        .gprs = gprs,
        .pc = &pc,
        .num_gprs = 32,
        .guest_arch = LEMU_ARCH_AARCH64,
        .env = NULL,
    };

    bool ok = lemu_native_dispatch_view(&view, fn);
    assert(ok);
    assert(gprs[0] == ((100ULL + (23ULL << 1)) ^ 0x55ULL));
    assert(gprs[1] == 23ULL);
    assert(gprs[2] == 146ULL);
    assert(gprs[3] == 0x55ULL);
    assert(pc == 0xdeadbeef00001234ULL);

    LemuNativeStats nst;
    lemu_native_get_stats(&nst);
    assert(nst.enabled && nst.loaded_blocks == 1 && nst.hits == 1 && nst.fallbacks == 0);

    lemu_native_shutdown();
    unlink(prof_path);
    unlink(aot_path);
    unlink(so_path);

    printf("[PASS] LEMU TIER-2 NATIVE-IZATION END-TO-END TEST PASSED!\n");
    return 0;
}
