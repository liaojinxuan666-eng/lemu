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

    /* Block 2: Coalesced AArch64 Tight Self-Loop (10,000 iters in 1 native call!)
     *   0: add  x0, x0, #3   (0x91000c00)
     *   1: sub  x1, x1, #1   (0xd1000421)
     *   2: cbnz x1, #-8      (0xb5ffffc1)
     */
    uint32_t blk_loop[3] = { 0x91000c00U, 0xd1000421U, 0xb5ffffc1U };
    TranslationBlock tb2 = tb0;
    tb2.pc = 0x400200ULL;
    tb2.cflags = CF_PCREL | 3;
    tb2.size = sizeof(blk_loop);
    tb2.icount = 3;
    lemu_aot_begin_tb(dummy_jit, &tb2);
    lemu_aot_record_tb(&tb2, tb2.pc, 0x100200ULL, blk_loop, dummy_jit, 16, 4);

    /* Block 3: AArch64 LDP + Hardware CRC32CX + STP (Last-Page Cache + SSE4.2)
     *   0: ldp     x0, x1, [x10, #0]   (0xa9400540)
     *   1: crc32cx w0, w0, x1          (0x9ac15c00)
     *   2: stp     x0, x1, [x10, #32]  (0xa9020540)
     *   3: ret     x30                 (0xd65f03c0)
     */
    uint32_t blk_crc[4] = { 0xa9400540U, 0x9ac15c00U, 0xa9020540U, 0xd65f03c0U };
    TranslationBlock tb3 = tb0;
    tb3.pc = 0x400300ULL;
    tb3.cflags = CF_PCREL | 4;
    tb3.size = sizeof(blk_crc);
    tb3.icount = 4;
    lemu_aot_begin_tb(dummy_jit, &tb3);
    lemu_aot_record_tb(&tb3, tb3.pc, 0x100300ULL, blk_crc, dummy_jit, 16, 4);

    /* Block 4: Memory-Aware Coalesced Tight Self-Loop (64x uint64 memcpy in 1 native call!)
     *   0: ldr  x0, [x10, #0]  (0xf9400140)
     *   1: str  x0, [x11, #0]  (0xf9000160)
     *   2: add  x10, x10, #8   (0x9100214a)
     *   3: add  x11, x11, #8   (0x9100216b)
     *   4: sub  x12, x12, #1   (0xd100058c)
     *   5: cbnz x12, #-20      (0xb5ffff6c)
     */
    uint32_t blk_memcpy[6] = {
        0xf9400140U, 0xf9000160U, 0x9100214aU,
        0x9100216bU, 0xd100058cU, 0xb5ffff6cU
    };
    TranslationBlock tb4 = tb0;
    tb4.pc = 0x400400ULL;
    tb4.cflags = CF_PCREL | 6;
    tb4.size = sizeof(blk_memcpy);
    tb4.icount = 6;
    lemu_aot_begin_tb(dummy_jit, &tb4);
    lemu_aot_record_tb(&tb4, tb4.pc, 0x100400ULL, blk_memcpy, dummy_jit, 16, 4);

    /* Block 5: NEON Vector FP32 FMLA.4S -> Host SSE/FMA
     *   0: fmla v0.4s, v1.4s, v2.4s (0x4e22cc20)
     *   1: ret  x30                 (0xd65f03c0)
     */
    uint32_t blk_fp32[2] = { 0x4e22cc20U, 0xd65f03c0U };
    TranslationBlock tb5 = tb0;
    tb5.pc = 0x400500ULL;
    tb5.cflags = CF_PCREL | 2;
    tb5.size = sizeof(blk_fp32);
    tb5.icount = 2;
    lemu_aot_begin_tb(dummy_jit, &tb5);
    lemu_aot_record_tb(&tb5, tb5.pc, 0x100500ULL, blk_fp32, dummy_jit, 16, 4);

    /* Block 6: AArch64 Post-Index LDR/STR + SUBS + B.NE Loop (32 qwords in 1 call!)
     *   0: ldr  x0, [x10], #8  (0xf8408540)
     *   1: str  x0, [x11], #8  (0xf8008560)
     *   2: subs x12, x12, #1   (0xf100058c)
     *   3: b.ne #-12           (0x54ffffa1)
     */
    uint32_t blk_postidx[4] = { 0xf8408540U, 0xf8008560U, 0xf100058cU, 0x54ffffa1U };
    TranslationBlock tb6 = tb0;
    tb6.pc = 0x400600ULL;
    tb6.cflags = CF_PCREL | 4;
    tb6.size = sizeof(blk_postidx);
    tb6.icount = 4;
    lemu_aot_begin_tb(dummy_jit, &tb6);
    lemu_aot_record_tb(&tb6, tb6.pc, 0x100600ULL, blk_postidx, dummy_jit, 16, 4);

    lemu_aot_shutdown();

    /* Phase 2: Run offline native-izer v2 (-O3 -march=native) */
    char cmd[512];
    snprintf(cmd, sizeof(cmd),
             "python3 docker/lemu-nativeize.py --profile %s --out %s --include-dir include --min-insns 1",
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
        .exit_req = NULL,
        .cc_src = NULL,
        .cc_op = NULL,
        .df = 1,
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

    /* --- Test Block 2: Coalesced Self-Loop (10,000 iters in 1 native call!) --- */
    uint64_t hlo2, hhi2;
    lemu_aot_hash128(blk_loop, sizeof(blk_loop), &hlo2, &hhi2);
    LemuNativeFn fn2 = lemu_native_lookup(hlo2, hhi2, tb2.flags, tb2.size);
    assert(fn2 != NULL);
    gprs[0] = 0ULL;
    gprs[1] = 10000ULL;
    pc = 0x400200ULL;
    assert(lemu_native_dispatch_view(&view, fn2));
    assert(gprs[0] == 30000ULL && gprs[1] == 0ULL && pc == 0x400200ULL + sizeof(blk_loop));

    /* --- Test Block 3: LDP + Hardware CRC32CX + STP --- */
    uint64_t hlo3, hhi3;
    lemu_aot_hash128(blk_crc, sizeof(blk_crc), &hlo3, &hhi3);
    LemuNativeFn fn3 = lemu_native_lookup(hlo3, hhi3, tb3.flags, tb3.size);
    assert(fn3 != NULL);
    uint64_t crc_init = 0x12345678ULL;
    uint64_t crc_data = 0xdeadbeefcafebabeULL;
    memcpy(g_sim_ram + 0, &crc_init, 8);
    memcpy(g_sim_ram + 8, &crc_data, 8);
    gprs[10] = 0x10000ULL;
    gprs[30] = 0x700000ULL;
    pc = 0x400300ULL;
    assert(lemu_native_dispatch_view(&view, fn3));
    uint64_t out_crc = 0, out_data = 0;
    memcpy(&out_crc, g_sim_ram + 32, 8);
    memcpy(&out_data, g_sim_ram + 40, 8);
    uint32_t exp_crc = lemu_crc32c_u64((uint32_t)crc_init, crc_data);
    assert(out_crc == (uint64_t)exp_crc && out_data == crc_data && pc == 0x700000ULL);

    LemuNativeStats nst;
    lemu_native_get_stats(&nst);
    /* --- Test Block 4: Memory-Aware Coalesced memcpy Loop (64 qwords in 1 call!) --- */
    uint64_t hlo4, hhi4;
    lemu_aot_hash128(blk_memcpy, sizeof(blk_memcpy), &hlo4, &hhi4);
    LemuNativeFn fn4 = lemu_native_lookup(hlo4, hhi4, tb4.flags, tb4.size);
    assert(fn4 != NULL);
    for (uint64_t k = 0; k < 64; k++) {
        uint64_t v = 0xa0000000ULL + k;
        memcpy(g_sim_ram + 512 + k * 8, &v, 8);
    }
    gprs[10] = 0x10000ULL + 512;
    gprs[11] = 0x10000ULL + 1024;
    gprs[12] = 64ULL;
    pc = 0x400400ULL;
    assert(lemu_native_dispatch_view(&view, fn4));
    assert(gprs[12] == 0ULL && pc == 0x400400ULL + sizeof(blk_memcpy));
    assert(memcmp(g_sim_ram + 512, g_sim_ram + 1024, 512) == 0);

    /* --- Test Block 5: NEON Vector FP32 FMLA.4S -> Host SSE/FMA --- */
    uint64_t hlo5, hhi5;
    lemu_aot_hash128(blk_fp32, sizeof(blk_fp32), &hlo5, &hhi5);
    LemuNativeFn fn5 = lemu_native_lookup(hlo5, hhi5, tb5.flags, tb5.size);
    assert(fn5 != NULL);
    float f0[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    float f1[4] = { 2.0f, 3.0f, 4.0f, 5.0f };
    float f2[4] = { 10.0f, 10.0f, 10.0f, 10.0f };
    memcpy(vregs[0], f0, 16);
    memcpy(vregs[1], f1, 16);
    memcpy(vregs[2], f2, 16);
    gprs[30] = 0x800000ULL;
    pc = 0x400500ULL;
    assert(lemu_native_dispatch_view(&view, fn5));
    float fout[4];
    memcpy(fout, vregs[0], 16);
    assert(fout[0] == 21.0f && fout[1] == 32.0f && fout[2] == 43.0f && fout[3] == 54.0f && pc == 0x800000ULL);

    lemu_native_get_stats(&nst);
    /* --- Test Block 6: AArch64 Post-Index LDR/STR + SUBS + B.NE Loop --- */
    uint64_t hlo6, hhi6;
    lemu_aot_hash128(blk_postidx, sizeof(blk_postidx), &hlo6, &hhi6);
    LemuNativeFn fn6 = lemu_native_lookup(hlo6, hhi6, tb6.flags, tb6.size);
    assert(fn6 != NULL);
    for (uint64_t k = 0; k < 32; k++) {
        uint64_t v = 0xb0000000ULL + k;
        memcpy(g_sim_ram + 2048 + k * 8, &v, 8);
    }
    gprs[10] = 0x10000ULL + 2048;
    gprs[11] = 0x10000ULL + 2560;
    gprs[12] = 32ULL;
    pc = 0x400600ULL;
    assert(lemu_native_dispatch_view(&view, fn6));
    assert(gprs[12] == 0ULL && pc == 0x400600ULL + sizeof(blk_postidx));
    assert(memcmp(g_sim_ram + 2048, g_sim_ram + 2560, 256) == 0);

    lemu_native_get_stats(&nst);
    assert(nst.enabled && nst.loaded_blocks == 7 && nst.hits == 7 && nst.fallbacks == 1);

    lemu_native_shutdown();
    unlink(prof_path);
    unlink(aot_path);
    unlink(so_path);

    printf("[PASS] LEMU TIER-2 NATIVE-IZATION V2 (MEM + NEON + AES-NI) E2E TEST PASSED!\n");
    return 0;
}
