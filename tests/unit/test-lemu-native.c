/*
 * End-to-end test for LEMU Tier-2 Hardware Native-ization v2:
 *  Block 0: AArch64 Integer + Safe Memory Load/Store (LDR/ADD/STR/RET)
 *           + TLB miss atomic rollback verification
 *  Block 1: AArch64 NEON 128-bit SIMD (ADD.4S) + ARMv8 Crypto (AESE+AESMC)
 *           + 128-bit SIMD RAM Load/Store (LDR Q / STR Q), compiled to host
 *           native SSE2/AVX2 + AES-NI via gcc -O3 -march=native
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
#include "exec/lemu-native-ops.h"

/* Simulated 4KB Guest RAM page at guest vaddr 0x10000 */
static uint8_t g_sim_ram[4096];

static void *sim_ram_ptr(void *env, uint64_t addr, uint32_t size, bool is_write)
{
    (void)env;
    (void)is_write;
    if (addr >= 0x10000ULL && (addr - 0x10000ULL) + size <= sizeof(g_sim_ram)) {
        return g_sim_ram + (addr - 0x10000ULL);
    }
    return NULL; /* Simulate SoftMMU TLB miss / unmapped page */
}

int main(int argc, char **argv)
{
    const char *so_path = (argc > 1) ? argv[1] : "../../test-lemu-native.so";
    const char *prof_path = "/tmp/lemu_native_v2_e2e.prof";
    const char *aot_path = "/tmp/lemu_native_v2_e2e.lemu-aot";
    unlink(prof_path);
    unlink(aot_path);
    unlink(so_path);

    /* Block 0: AArch64 Safe Memory + Integer ALU
     *   ldr x0, [x10, #0]    (0xf9400140)
     *   add x0, x0, #42      (0x9100a800)
     *   str x0, [x10, #8]    (0xf9000540)
     *   ret x30              (0xd65f03c0)
     */
    uint32_t blk_mem[4] = {
        0xf9400140U,
        0x9100a800U,
        0xf9000540U,
        0xd65f03c0U,
    };

    /* Block 1: AArch64 NEON 128-bit SIMD + ARMv8 AES Crypto + 128-bit RAM I/O
     *   ldr  q0, [x10, #0]           (0x3dc00140)
     *   add  v0.4s, v0.4s, v1.4s     (0x4ea18400)
     *   aese v0.16b, v2.16b          (0x4e284840)
     *   aesmc v0.16b, v0.16b         (0x4e286800)
     *   str  q0, [x10, #16]          (0x3d800540)
     *   ret  x30                     (0xd65f03c0)
     */
    uint32_t blk_simd_aes[6] = {
        0x3dc00140U,
        0x4ea18400U,
        0x4e284840U,
        0x4e286800U,
        0x3d800540U,
        0xd65f03c0U,
    };

    /* Phase 1: Record both TBs and export LEMU_NATIVE_PROFILE */
    setenv("LEMU_AOT_FILE", aot_path, 1);
    setenv("LEMU_AOT_MODE", "record", 1);
    setenv("LEMU_NATIVE_PROFILE", prof_path, 1);
    setenv("LEMU_AOT_STATS", "1", 1);
    lemu_aot_init();

    uint8_t dummy_jit[32];
    memset(dummy_jit, 0x90, sizeof(dummy_jit));

    TranslationBlock tb0;
    memset(&tb0, 0, sizeof(tb0));
    tb0.pc = 0x400000ULL;
    tb0.flags = 0x10;
    tb0.cflags = CF_PCREL | 4;
    tb0.size = sizeof(blk_mem);
    tb0.icount = 4;
    tb0.jmp_reset_offset[0] = tb0.jmp_reset_offset[1] = 0xffff;
    tb0.jmp_insn_offset[0] = tb0.jmp_insn_offset[1] = 0xffff;
    lemu_aot_begin_tb(dummy_jit, &tb0);
    lemu_aot_record_tb(&tb0, tb0.pc, 0x100000ULL, blk_mem, dummy_jit, 16, 4);

    TranslationBlock tb1 = tb0;
    tb1.pc = 0x400100ULL;
    tb1.cflags = CF_PCREL | 6;
    tb1.size = sizeof(blk_simd_aes);
    tb1.icount = 6;
    lemu_aot_begin_tb(dummy_jit, &tb1);
    lemu_aot_record_tb(&tb1, tb1.pc, 0x100100ULL, blk_simd_aes, dummy_jit, 16, 4);

    lemu_aot_shutdown();

    /* Phase 2: Run offline native-izer v2 (-O3 -march=native) */
    char cmd[512];
    snprintf(cmd, sizeof(cmd),
             "python3 docker/lemu-nativeize.py --profile %s --out %s --include-dir include",
             prof_path, so_path);
    assert(system(cmd) == 0);

    /* Phase 3: Load hardware-native .so and execute both blocks */
    setenv("LEMU_NATIVE_SO", so_path, 1);
    lemu_native_init();
    assert(lemu_native_is_enabled());

    uint64_t gprs[32];
    uint8_t vregs[32][16];
    memset(gprs, 0, sizeof(gprs));
    memset(vregs, 0, sizeof(vregs));
    memset(g_sim_ram, 0, sizeof(g_sim_ram));

    /* --- Test Block 0: Memory Fast-Path Hit + TLB Miss Atomic Rollback --- */
    uint64_t hlo0, hhi0;
    lemu_aot_hash128(blk_mem, sizeof(blk_mem), &hlo0, &hhi0);
    LemuNativeFn fn0 = lemu_native_lookup(hlo0, hhi0, tb0.flags, tb0.size);
    assert(fn0 != NULL);

    uint64_t in_val = 1000ULL;
    memcpy(g_sim_ram + 0, &in_val, 8);
    gprs[10] = 0x10000ULL;
    gprs[30] = 0x500000ULL;
    uint64_t pc = 0x400000ULL;

    LemuNativeCpuView view = {
        .gprs = gprs,
        .pc = &pc,
        .vregs_base = &vregs[0][0],
        .vreg_stride = 16,
        .num_gprs = 32,
        .num_vregs = 32,
        .guest_arch = LEMU_ARCH_AARCH64,
        .env = NULL,
        .ram_ptr = sim_ram_ptr,
    };

    assert(lemu_native_dispatch_view(&view, fn0));
    uint64_t out_val = 0;
    memcpy(&out_val, g_sim_ram + 8, 8);
    assert(gprs[0] == 1042ULL && out_val == 1042ULL && pc == 0x500000ULL);

    /* Simulate TLB miss (unmapped address 0x99990000) -> MUST fallback with zero state mutation */
    gprs[0] = 777ULL;
    gprs[10] = 0x99990000ULL;
    pc = 0x400000ULL;
    assert(!lemu_native_dispatch_view(&view, fn0));
    assert(gprs[0] == 777ULL && pc == 0x400000ULL);

    /* --- Test Block 1: NEON ADD.4S + ARMv8 AESE+AESMC -> Host SSE2 + AES-NI --- */
    uint64_t hlo1, hhi1;
    lemu_aot_hash128(blk_simd_aes, sizeof(blk_simd_aes), &hlo1, &hhi1);
    LemuNativeFn fn1 = lemu_native_lookup(hlo1, hhi1, tb1.flags, tb1.size);
    assert(fn1 != NULL);

    uint32_t vec_a[4] = { 10, 20, 30, 40 };
    uint32_t vec_b[4] = { 1, 2, 3, 4 };
    uint8_t aes_key[16] = {
        0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07,
        0x08,0x09,0x0a,0x0b,0x0c,0x0d,0x0e,0x0f
    };
    memcpy(g_sim_ram + 0, vec_a, 16);
    memcpy(vregs[1], vec_b, 16);
    memcpy(vregs[2], aes_key, 16);
    gprs[10] = 0x10000ULL;
    gprs[30] = 0x600000ULL;
    pc = 0x400100ULL;

    assert(lemu_native_dispatch_view(&view, fn1));
    assert(pc == 0x600000ULL);

    /* Compute expected reference via lemu_v128_add_i32 + lemu_arm64_aese_aesmc */
    uint8_t expected[16];
    lemu_v128_add_i32(expected, (const uint8_t *)vec_a, (const uint8_t *)vec_b);
    lemu_arm64_aese_aesmc(expected, aes_key);
    assert(memcmp(vregs[0], expected, 16) == 0);
    assert(memcmp(g_sim_ram + 16, expected, 16) == 0);

    LemuNativeStats nst;
    lemu_native_get_stats(&nst);
    assert(nst.enabled && nst.loaded_blocks == 2 && nst.hits == 2 && nst.fallbacks == 1);

    lemu_native_shutdown();
    unlink(prof_path);
    unlink(aot_path);
    unlink(so_path);

    printf("[PASS] LEMU TIER-2 NATIVE-IZATION V2 (MEM + NEON + AES-NI) E2E TEST PASSED!\n");
    return 0;
}
