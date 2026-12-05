#!/usr/bin/env python3
"""
LEMU Hardware Native-izer v4 (lemu-nativeize.py)

Post-precompile / post-run Tier-2 optimizer supporting:
  - Guest Architectures: AArch64, x86_64, and RISC-V 64 (RV64I/M)
  - Memory-Aware Coalesced Tight Self-Loops (memcpy/array/streaming loops with
    exact per-iteration rollback on SoftMMU TLB miss)
  - 1-entry Last-Page TLB Cache & Safe SoftMMU Load/Store (LDR/STR/LDP/STP/LD/SD)
  - Hardware SIMD, Vector FP32 & Crypto 1-to-1 Mapping:
      NEON (ADD/SUB/EOR/AND/ORR/FADD/FMUL/FMLA) <-> SSE/AVX/FMA
      ARMv8 AES (AESE+AESMC) <-> AES-NI
      ARMv8 CRC32CX <-> SSE4.2 CRC32
"""

import argparse
import json
import os
import platform
import struct
import subprocess
import sys
import tempfile

LEMU_ARCH_X86_64 = 1
LEMU_ARCH_AARCH64 = 2
LEMU_ARCH_RISCV64 = 3


def detect_host_arch() -> tuple[int, str]:
    m = platform.machine().lower()
    if m in ("x86_64", "amd64"):
        return LEMU_ARCH_X86_64, "x86_64"
    if m in ("aarch64", "arm64"):
        return LEMU_ARCH_AARCH64, "aarch64"
    raise RuntimeError(f"Unsupported host arch: {m}")


def sign_extend(val: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return (val & (sign - 1)) - (val & sign)


def lift_aarch64_block(raw: bytes) -> dict | None:
    if len(raw) == 0 or (len(raw) % 4) != 0:
        return None

    stmts: list[str] = []
    n_insns = len(raw) // 4
    pc_updated = False
    uses_mem = False
    saw_store = False
    loop_cond: str | None = None
    i = 0

    def r_read(reg: int) -> str:
        return "0ULL" if reg == 31 else f"g[{reg}]"

    def r_write(reg: int, expr: str) -> str:
        return f"(void)({expr});" if reg == 31 else f"g[{reg}] = ({expr});"

    while i < n_insns:
        insn = struct.unpack_from("<I", raw, i * 4)[0]

        if insn == 0xD503201F:  # NOP
            i += 1
            continue

        # Fused ARMv8 Crypto: AESE + AESMC
        if (insn & 0xFFFFFC00) == 0x4E284800 and (i + 1) < n_insns:
            next_insn = struct.unpack_from("<I", raw, (i + 1) * 4)[0]
            rd, rn = insn & 31, (insn >> 5) & 31
            if (next_insn & 0xFFFFFC00) == 0x4E286800:
                if (next_insn & 31) == rd and ((next_insn >> 5) & 31) == rd:
                    stmts.append(f"lemu_arm64_aese_aesmc(v[{rd}], v[{rn}]);")
                    i += 2
                    continue

        # ARMv8 CRC32CX Wd, Wn, Xm
        if (insn & 0xFFE0FC00) == 0x9AC05C00:
            rm, rn, rd = (insn >> 16) & 31, (insn >> 5) & 31, insn & 31
            stmts.append(r_write(rd, f"(uint64_t)lemu_crc32c_u64((uint32_t){r_read(rn)}, {r_read(rm)})"))
            i += 1
            continue

        # NEON 128-bit Vector FP32: FADD.4S / FMUL.4S / FMLA.4S
        if (insn & 0xFFE0FC00) == 0x4E20D400:  # FADD Vd.4S, Vn.4S, Vm.4S
            stmts.append(f"lemu_v128_fadd_f32(v[{insn & 31}], v[{(insn >> 5) & 31}], v[{(insn >> 16) & 31}]);")
            i += 1
            continue
        if (insn & 0xFFE0FC00) == 0x6E20DC00:  # FMUL Vd.4S, Vn.4S, Vm.4S
            stmts.append(f"lemu_v128_fmul_f32(v[{insn & 31}], v[{(insn >> 5) & 31}], v[{(insn >> 16) & 31}]);")
            i += 1
            continue
        if (insn & 0xFFE0FC00) == 0x4E20CC00:  # FMLA Vd.4S, Vn.4S, Vm.4S
            stmts.append(f"lemu_v128_fmla_f32(v[{insn & 31}], v[{(insn >> 5) & 31}], v[{(insn >> 16) & 31}]);")
            i += 1
            continue

        # NEON 128-bit Integer & Bitwise
        if (insn & 0xFFE0FC00) == 0x4EA08400:
            stmts.append(f"lemu_v128_add_i32(v[{insn & 31}], v[{(insn >> 5) & 31}], v[{(insn >> 16) & 31}]);")
            i += 1; continue
        if (insn & 0xFFE0FC00) == 0x6EA08400:
            stmts.append(f"lemu_v128_sub_i32(v[{insn & 31}], v[{(insn >> 5) & 31}], v[{(insn >> 16) & 31}]);")
            i += 1; continue
        if (insn & 0xFFE0FC00) == 0x6E201C00:
            stmts.append(f"lemu_v128_xor(v[{insn & 31}], v[{(insn >> 5) & 31}], v[{(insn >> 16) & 31}]);")
            i += 1; continue
        if (insn & 0xFFE0FC00) == 0x4E201C00:
            stmts.append(f"lemu_v128_and(v[{insn & 31}], v[{(insn >> 5) & 31}], v[{(insn >> 16) & 31}]);")
            i += 1; continue
        if (insn & 0xFFE0FC00) == 0x4EA01C00:
            stmts.append(f"lemu_v128_or(v[{insn & 31}], v[{(insn >> 5) & 31}], v[{(insn >> 16) & 31}]);")
            i += 1; continue

        # LDP Xt1, Xt2, [Xn, #imm]
        if (insn & 0xFFC00000) == 0xA9400000:
            if saw_store:
                return None
            imm7 = sign_extend((insn >> 15) & 0x7F, 7) * 8
            rt2, rn, rt1 = (insn >> 10) & 31, (insn >> 5) & 31, insn & 31
            uses_mem = True
            stmts.append(
                f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, (uint64_t)((int64_t)g[{rn}] + {imm7}LL), 16, false); "
                f"if (!hp) goto mem_abort; "
                f"uint64_t t1, t2; memcpy(&t1, hp, 8); memcpy(&t2, (uint8_t *)hp + 8, 8); "
                f"{r_write(rt1, 't1')} {r_write(rt2, 't2')} }}"
            )
            i += 1; continue

        # STP Xt1, Xt2, [Xn, #imm]
        if (insn & 0xFFC00000) == 0xA9000000:
            imm7 = sign_extend((insn >> 15) & 0x7F, 7) * 8
            rt2, rn, rt1 = (insn >> 10) & 31, (insn >> 5) & 31, insn & 31
            uses_mem = True; saw_store = True
            stmts.append(
                f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, (uint64_t)((int64_t)g[{rn}] + {imm7}LL), 16, true); "
                f"if (!hp) goto mem_abort; "
                f"uint64_t t1 = {r_read(rt1)}, t2 = {r_read(rt2)}; "
                f"memcpy(hp, &t1, 8); memcpy((uint8_t *)hp + 8, &t2, 8); }}"
            )
            i += 1; continue

        # LDR Xt, [Xn, #pimm]
        if (insn & 0xFFC00000) == 0xF9400000:
            if saw_store:
                return None
            imm12 = ((insn >> 10) & 0xFFF) * 8
            rn, rt = (insn >> 5) & 31, insn & 31
            uses_mem = True
            stmts.append(
                f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[{rn}] + {imm12}ULL, 8, false); "
                f"if (!hp) goto mem_abort; "
                f"uint64_t tmp; memcpy(&tmp, hp, 8); {r_write(rt, 'tmp')} }}"
            )
            i += 1; continue

        # STR Xt, [Xn, #pimm]
        if (insn & 0xFFC00000) == 0xF9000000:
            imm12 = ((insn >> 10) & 0xFFF) * 8
            rn, rt = (insn >> 5) & 31, insn & 31
            uses_mem = True; saw_store = True
            stmts.append(
                f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[{rn}] + {imm12}ULL, 8, true); "
                f"if (!hp) goto mem_abort; "
                f"uint64_t tmp = {r_read(rt)}; memcpy(hp, &tmp, 8); }}"
            )
            i += 1; continue

        # LDR Qt, [Xn, #pimm]
        if (insn & 0xFFC00000) == 0x3DC00000:
            if saw_store:
                return None
            imm12 = ((insn >> 10) & 0xFFF) * 16
            rn, rt = (insn >> 5) & 31, insn & 31
            uses_mem = True
            stmts.append(
                f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[{rn}] + {imm12}ULL, 16, false); "
                f"if (!hp) goto mem_abort; memcpy(v[{rt}], hp, 16); }}"
            )
            i += 1; continue

        # STR Qt, [Xn, #pimm]
        if (insn & 0xFFC00000) == 0x3D800000:
            imm12 = ((insn >> 10) & 0xFFF) * 16
            rn, rt = (insn >> 5) & 31, insn & 31
            uses_mem = True; saw_store = True
            stmts.append(
                f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[{rn}] + {imm12}ULL, 16, true); "
                f"if (!hp) goto mem_abort; memcpy(hp, v[{rt}], 16); }}"
            )
            i += 1; continue

        # ADD / SUB (64-bit immediate)
        if (insn & 0xBF800000) == 0x91000000:
            is_sub = (insn >> 30) & 1
            sh = (insn >> 22) & 1
            imm12 = ((insn >> 10) & 0xFFF) << (12 if sh else 0)
            rn, rd = (insn >> 5) & 31, insn & 31
            stmts.append(f"g[{rd}] = g[{rn}] {'-' if is_sub else '+'} {imm12}ULL;")
            i += 1; continue

        # MOVZ / MOVK / MOVN
        if (insn & 0x9F800000) == 0x92800000:
            opc, hw, imm16, rd = (insn >> 29) & 3, (insn >> 21) & 3, (insn >> 5) & 0xFFFF, insn & 31
            shift = hw * 16
            if opc == 2:
                stmts.append(r_write(rd, f"({imm16}ULL << {shift})"))
            elif opc == 3:
                mask = ~(0xFFFF << shift) & 0xFFFFFFFFFFFFFFFF
                stmts.append(r_write(rd, f"(g[{rd}] & 0x{mask:016x}ULL) | ({imm16}ULL << {shift})"))
            elif opc == 0:
                stmts.append(r_write(rd, f"~({imm16}ULL << {shift})"))
            else:
                return None
            i += 1; continue

        # ADD / SUB shifted register
        if (insn & 0xBF200000) == 0x8B000000:
            is_sub, stype = (insn >> 30) & 1, (insn >> 22) & 3
            rm, imm6, rn, rd = (insn >> 16) & 31, (insn >> 10) & 63, (insn >> 5) & 31, insn & 31
            if stype == 3:
                return None
            rhs = r_read(rm)
            if imm6:
                rhs = [f"({rhs} << {imm6})", f"({rhs} >> {imm6})", f"((uint64_t)((int64_t){rhs} >> {imm6}))"][stype]
            stmts.append(r_write(rd, f"{r_read(rn)} {'-' if is_sub else '+'} {rhs}"))
            i += 1; continue

        # Logical shifted register
        if (insn & 0x9F000000) == 0x8A000000:
            opc, stype, n_bit = (insn >> 29) & 3, (insn >> 22) & 3, (insn >> 21) & 1
            rm, imm6, rn, rd = (insn >> 16) & 31, (insn >> 10) & 63, (insn >> 5) & 31, insn & 31
            if opc == 3 or stype == 3:
                return None
            rhs = r_read(rm)
            if imm6:
                rhs = [f"({rhs} << {imm6})", f"({rhs} >> {imm6})", f"((uint64_t)((int64_t){rhs} >> {imm6}))"][stype]
            if n_bit:
                rhs = f"(~{rhs})"
            stmts.append(r_write(rd, f"{r_read(rn)} {['&', '|', '^'][opc]} {rhs}"))
            i += 1; continue

        # MADD / MSUB / MUL
        if (insn & 0xFFE00000) == 0x9B000000:
            rm, o0, ra, rn, rd = (insn >> 16) & 31, (insn >> 15) & 1, (insn >> 10) & 31, (insn >> 5) & 31, insn & 31
            stmts.append(r_write(rd, f"{r_read(ra)} {'-' if o0 else '+'} ({r_read(rn)} * {r_read(rm)})"))
            i += 1; continue

        # Memory-Aware Tight Self-Loop: CBZ / CBNZ Xt, #-back_off targeting offset 0
        if (insn & 0xFE000000) == 0xB4000000 and i == n_insns - 1:
            is_nz = (insn >> 24) & 1
            imm19 = sign_extend((insn >> 5) & 0x7FFFF, 19)
            rt = insn & 31
            if (i + imm19) == 0:
                loop_cond = f"({r_read(rt)} != 0ULL)" if is_nz else f"({r_read(rt)} == 0ULL)"
                pc_updated = True
                i += 1; continue
            return None

        # B imm26
        if (insn & 0xFC000000) == 0x14000000 and i == n_insns - 1:
            imm26 = sign_extend(insn & 0x03FFFFFF, 26)
            stmts.append(f"next_pc = (uint64_t)((int64_t)(*cpu->pc) + {(i + imm26) * 4}LL);")
            pc_updated = True; i += 1; continue

        # RET Xn
        if (insn & 0xFFFFFC1F) == 0xD65F0000 and i == n_insns - 1:
            stmts.append(f"next_pc = {r_read((insn >> 5) & 31)};")
            pc_updated = True; i += 1; continue

        return None

    if not pc_updated:
        stmts.append(f"next_pc = (*cpu->pc) + {len(raw)}ULL;")
    return {"stmts": stmts, "uses_mem": uses_mem, "loop_cond": loop_cond, "fallthrough_size": len(raw)}


def lift_x86_64_block(raw: bytes) -> dict | None:
    if len(raw) == 0:
        return None
    stmts: list[str] = []
    pos, n = 0, len(raw)
    uses_mem, saw_store = False, False

    while pos < n:
        b = raw[pos]
        if b == 0x90:
            pos += 1; continue

        # SSE FP32 ADDPS / MULPS: [REX] 0F 58/59 modrm
        if b == 0x0F and pos + 2 < n and raw[pos + 1] in (0x58, 0x59):
            modrm = raw[pos + 2]
            if (modrm >> 6) == 3:
                dst, src = (modrm >> 3) & 7, modrm & 7
                fn = "lemu_v128_fadd_f32" if raw[pos + 1] == 0x58 else "lemu_v128_fmul_f32"
                stmts.append(f"{fn}(v[{dst}], v[{dst}], v[{src}]);")
                pos += 3; continue

        # SSE4.2 CRC32 r64, r64
        if b == 0xF2 and pos + 5 < n and 0x48 <= raw[pos + 1] <= 0x4F:
            rex = raw[pos + 1]
            if raw[pos + 2] == 0x0F and raw[pos + 3] == 0x38 and raw[pos + 4] == 0xF1:
                modrm = raw[pos + 5]
                if (modrm >> 6) == 3:
                    dst = (((rex >> 2) & 1) << 3) | ((modrm >> 3) & 7)
                    src = ((rex & 1) << 3) | (modrm & 7)
                    stmts.append(f"g[{dst}] = (uint64_t)lemu_crc32c_u64((uint32_t)g[{dst}], g[{src}]);")
                    pos += 6; continue
            return None

        # SSE2 / AES-NI (0x66 prefix)
        if b == 0x66 and pos + 3 < n:
            p = pos + 1
            rex_r = rex_b = 0
            if 0x40 <= raw[p] <= 0x4F:
                rex_r = ((raw[p] >> 2) & 1) << 3
                rex_b = (raw[p] & 1) << 3
                p += 1
            if p + 2 < n and raw[p] == 0x0F:
                op2 = raw[p + 1]
                if op2 == 0x38 and p + 3 < n and raw[p + 2] == 0xDC:
                    modrm = raw[p + 3]
                    if (modrm >> 6) == 3:
                        stmts.append(f"lemu_aes_enc_round(v[{rex_r | ((modrm >> 3) & 7)}], v[{rex_b | (modrm & 7)}]);")
                        pos = p + 4; continue
                sse_map = {0xFE: "lemu_v128_add_i32", 0xFA: "lemu_v128_sub_i32",
                           0xEF: "lemu_v128_xor", 0xDB: "lemu_v128_and", 0xEB: "lemu_v128_or"}
                if op2 in sse_map and p + 2 < n:
                    modrm = raw[p + 2]
                    if (modrm >> 6) == 3:
                        dst, src = rex_r | ((modrm >> 3) & 7), rex_b | (modrm & 7)
                        stmts.append(f"{sse_map[op2]}(v[{dst}], v[{dst}], v[{src}]);")
                        pos = p + 3; continue
            return None

        # REX.W 64-bit integer & safe memory
        if 0x48 <= b <= 0x4F and pos + 1 < n:
            rex_r, rex_b, op = ((b >> 2) & 1) << 3, (b & 1) << 3, raw[pos + 1]
            if 0xB8 <= op <= 0xBF and pos + 10 <= n:
                imm64 = struct.unpack_from("<Q", raw, pos + 2)[0]
                stmts.append(f"g[{rex_b | (op - 0xB8)}] = 0x{imm64:016x}ULL;")
                pos += 10; continue
            if op == 0x89 and pos + 3 <= n:
                modrm = raw[pos + 2]; mod, src, rm = modrm >> 6, rex_r | ((modrm >> 3) & 7), modrm & 7; dst = rex_b | rm
                if mod == 3:
                    stmts.append(f"g[{dst}] = g[{src}];"); pos += 3; continue
                if mod == 0 and rm not in (4, 5):
                    uses_mem = saw_store = True
                    stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[{dst}], 8, true); if (!hp) goto mem_abort; memcpy(hp, &g[{src}], 8); }}")
                    pos += 3; continue
                if mod == 1 and rm != 4 and pos + 4 <= n:
                    disp8 = sign_extend(raw[pos + 3], 8); uses_mem = saw_store = True
                    stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, (uint64_t)((int64_t)g[{dst}] + {disp8}LL), 8, true); if (!hp) goto mem_abort; memcpy(hp, &g[{src}], 8); }}")
                    pos += 4; continue
            if op == 0x8B and pos + 3 <= n:
                modrm = raw[pos + 2]; mod, dst, rm = modrm >> 6, rex_r | ((modrm >> 3) & 7), modrm & 7; src = rex_b | rm
                if mod == 3:
                    stmts.append(f"g[{dst}] = g[{src}];"); pos += 3; continue
                if mod == 0 and rm not in (4, 5) and not saw_store:
                    uses_mem = True
                    stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[{src}], 8, false); if (!hp) goto mem_abort; memcpy(&g[{dst}], hp, 8); }}")
                    pos += 3; continue
                if mod == 1 and rm != 4 and pos + 4 <= n and not saw_store:
                    disp8 = sign_extend(raw[pos + 3], 8); uses_mem = True
                    stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, (uint64_t)((int64_t)g[{src}] + {disp8}LL), 8, false); if (!hp) goto mem_abort; memcpy(&g[{dst}], hp, 8); }}")
                    pos += 4; continue
            if op == 0x0F and pos + 4 <= n and raw[pos + 2] == 0xAF:
                modrm = raw[pos + 3]
                if (modrm >> 6) == 3:
                    stmts.append(f"g[{rex_r | ((modrm >> 3) & 7)}] *= g[{rex_b | (modrm & 7)}];")
                    pos += 4; continue
        return None

    stmts.append(f"next_pc = (*cpu->pc) + {n}ULL;")
    return {"stmts": stmts, "uses_mem": uses_mem, "loop_cond": None, "fallthrough_size": n}


def lift_riscv64_block(raw: bytes) -> dict | None:
    """Lift a 32-bit uncompressed RV64I/M basic block or BNE self-loop."""
    if len(raw) == 0 or (len(raw) % 4) != 0:
        return None
    stmts: list[str] = []
    n_insns = len(raw) // 4
    uses_mem = saw_store = pc_updated = False
    loop_cond: str | None = None

    def r_read(reg: int) -> str:
        return "0ULL" if reg == 0 else f"g[{reg}]"

    def r_write(reg: int, expr: str) -> str:
        return f"(void)({expr});" if reg == 0 else f"g[{reg}] = ({expr});"

    for i in range(n_insns):
        insn = struct.unpack_from("<I", raw, i * 4)[0]
        opcode = insn & 0x7F
        rd = (insn >> 7) & 31
        f3 = (insn >> 12) & 7
        rs1 = (insn >> 15) & 31
        rs2 = (insn >> 20) & 31
        f7 = (insn >> 25) & 0x7F

        # OP-IMM (ADDI / XORI / ORI / ANDI)
        if opcode == 0x13 and f3 in (0, 4, 6, 7):
            imm12 = sign_extend((insn >> 20) & 0xFFF, 12)
            op = {0: "+", 4: "^", 6: "|", 7: "&"}[f3]
            stmts.append(r_write(rd, f"(uint64_t)((int64_t){r_read(rs1)} {op} {imm12}LL)"))
            continue

        # OP (ADD/SUB/XOR/OR/AND/MUL)
        if opcode == 0x33:
            if f7 == 0x00 and f3 in (0, 4, 6, 7):
                op = {0: "+", 4: "^", 6: "|", 7: "&"}[f3]
                stmts.append(r_write(rd, f"{r_read(rs1)} {op} {r_read(rs2)}"))
                continue
            if f7 == 0x20 and f3 == 0:  # SUB
                stmts.append(r_write(rd, f"{r_read(rs1)} - {r_read(rs2)}"))
                continue
            if f7 == 0x01 and f3 == 0:  # MUL
                stmts.append(r_write(rd, f"{r_read(rs1)} * {r_read(rs2)}"))
                continue
            return None

        # LD rd, imm(rs1)
        if opcode == 0x03 and f3 == 3:
            if saw_store:
                return None
            imm12 = sign_extend((insn >> 20) & 0xFFF, 12)
            uses_mem = True
            stmts.append(
                f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, (uint64_t)((int64_t){r_read(rs1)} + {imm12}LL), 8, false); "
                f"if (!hp) goto mem_abort; uint64_t tmp; memcpy(&tmp, hp, 8); {r_write(rd, 'tmp')} }}"
            )
            continue

        # SD rs2, imm(rs1)
        if opcode == 0x23 and f3 == 3:
            imm12 = sign_extend((((insn >> 25) & 0x7F) << 5) | ((insn >> 7) & 0x1F), 12)
            uses_mem = saw_store = True
            stmts.append(
                f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, (uint64_t)((int64_t){r_read(rs1)} + {imm12}LL), 8, true); "
                f"if (!hp) goto mem_abort; uint64_t tmp = {r_read(rs2)}; memcpy(hp, &tmp, 8); }}"
            )
            continue

        # BNE rs1, rs2, #-back_off targeting offset 0 (last insn)
        if opcode == 0x63 and f3 == 1 and i == n_insns - 1:
            b12 = (insn >> 31) & 1
            b11 = (insn >> 7) & 1
            b10_5 = (insn >> 25) & 0x3F
            b4_1 = (insn >> 8) & 0xF
            imm13 = sign_extend((b12 << 12) | (b11 << 11) | (b10_5 << 5) | (b4_1 << 1), 13)
            if (i * 4 + imm13) == 0:
                loop_cond = f"({r_read(rs1)} != {r_read(rs2)})"
                pc_updated = True
                continue
            return None

        # JALR rd, imm(rs1) (includes RET = jalr x0, 0(x1))
        if opcode == 0x67 and f3 == 0 and i == n_insns - 1:
            imm12 = sign_extend((insn >> 20) & 0xFFF, 12)
            stmts.append(f"uint64_t _tgt = ((uint64_t)((int64_t){r_read(rs1)} + {imm12}LL)) & ~1ULL;")
            if rd != 0:
                stmts.append(f"g[{rd}] = (*cpu->pc) + {(i + 1) * 4}ULL;")
            stmts.append("next_pc = _tgt;")
            pc_updated = True
            continue

        return None

    if not pc_updated:
        stmts.append(f"next_pc = (*cpu->pc) + {len(raw)}ULL;")
    return {"stmts": stmts, "uses_mem": uses_mem, "loop_cond": loop_cond, "fallthrough_size": len(raw)}


def generate_c_source(entries: list[dict], host_arch: int, guest_arch: int, build_info: str) -> str:
    n_gprs = 16 if guest_arch == LEMU_ARCH_X86_64 else 32
    n_vregs = 16 if guest_arch == LEMU_ARCH_X86_64 else (32 if guest_arch == LEMU_ARCH_AARCH64 else 0)

    lines = [
        "/* Auto-generated by lemu-nativeize.py v4 — Tier-2 Hardware-Native Module */",
        "#include <stdint.h>",
        "#include <stddef.h>",
        "#include <stdbool.h>",
        "#include <string.h>",
        '#include "exec/lemu-native.h"',
        '#include "exec/lemu-native-ops.h"',
        "",
    ]

    table_rows = []
    for idx, e in enumerate(entries):
        fn_name = f"lemu_native_blk_{idx}"
        uses_mem = e["uses_mem"]
        loop_cond = e["loop_cond"]
        uses_vec = n_vregs > 0 and any("v[" in st for st in e["stmts"])

        lines.append(f"static int {fn_name}(LemuNativeCpuView *cpu)")
        lines.append("{")
        if uses_mem:
            lines.append("    if (!cpu->ram_ptr) return LEMU_NATIVE_FALLBACK;")
            lines.append("    LemuFastPageCache pcache = { 0, NULL, 0, NULL };")
            lines.append(f"    uint64_t g[{n_gprs}];")
            lines.append("    memcpy(g, cpu->gprs, sizeof(g));")
        else:
            lines.append("    uint64_t *restrict g = cpu->gprs;")

        if uses_vec:
            lines.append("    if (!cpu->vregs_base) return LEMU_NATIVE_FALLBACK;")
            if uses_mem:
                lines.append(f"    uint8_t v[{n_vregs}][16];")
                lines.append(f"    for (uint32_t vi = 0; vi < {n_vregs}; vi++) memcpy(v[vi], lemu_vreg_ptr(cpu, vi), 16);")
            else:
                lines.append(f"    uint8_t *v[{n_vregs}];")
                lines.append(f"    for (uint32_t vi = 0; vi < {n_vregs}; vi++) v[vi] = lemu_vreg_ptr(cpu, vi);")

        lines.append("    uint64_t next_pc = *cpu->pc;")

        if loop_cond:
            lines.append("    uint32_t _iter = 0;")
            if uses_mem:
                lines.append(f"    uint64_t _snap_g[{n_gprs}];")
                if uses_vec:
                    lines.append(f"    uint8_t _snap_v[{n_vregs}][16];")
            lines.append("    for (; _iter < 65536U; _iter++) {")
            if uses_mem:
                lines.append("        memcpy(_snap_g, g, sizeof(g));")
                if uses_vec:
                    lines.append("        memcpy(_snap_v, v, sizeof(v));")
            for st in e["stmts"]:
                lines.append(f"        {st}")
            lines.append(f"        if (!{loop_cond}) {{")
            lines.append(f"            next_pc = (*cpu->pc) + {e['fallthrough_size']}ULL;")
            lines.append("            break;")
            lines.append("        }")
            lines.append("        if ((_iter & 1023U) == 1023U && cpu->exit_req && *cpu->exit_req) {")
            lines.append("            next_pc = *cpu->pc;")
            lines.append("            break;")
            lines.append("        }")
            lines.append("    }")
        else:
            for st in e["stmts"]:
                lines.append(f"    {st}")

        if uses_mem:
            lines.append("    memcpy(cpu->gprs, g, sizeof(g));")
            if uses_vec:
                lines.append(f"    for (uint32_t vi = 0; vi < {n_vregs}; vi++) memcpy(lemu_vreg_ptr(cpu, vi), v[vi], 16);")
        lines.append("    *cpu->pc = next_pc;")
        lines.append("    return LEMU_NATIVE_HANDLED;")

        if uses_mem:
            lines.append("mem_abort:")
            if loop_cond:
                lines.append("    if (_iter == 0) return LEMU_NATIVE_FALLBACK;")
                lines.append("    memcpy(cpu->gprs, _snap_g, sizeof(_snap_g));")
                if uses_vec:
                    lines.append(f"    for (uint32_t vi = 0; vi < {n_vregs}; vi++) memcpy(lemu_vreg_ptr(cpu, vi), _snap_v[vi], 16);")
                lines.append("    return LEMU_NATIVE_HANDLED;")
            else:
                lines.append("    return LEMU_NATIVE_FALLBACK;")

        lines.append("}")
        lines.append("")
        table_rows.append(
            f'    {{ 0x{e["hash_lo"]}ULL, 0x{e["hash_hi"]}ULL, '
            f'{e["guest_size"]}U, {e["flags"]}U, "{fn_name}", {fn_name} }},'
        )

    lines.append("static const LemuNativeEntry g_native_entries[] = {")
    lines.extend(table_rows)
    lines.append("};")
    lines.append("")
    lines.append("const LemuNativeModule lemu_native_module = {")
    lines.append("    .abi_version = LEMU_NATIVE_ABI_VERSION,")
    lines.append(f"    .host_arch   = {host_arch}U,")
    lines.append(f"    .guest_arch  = {guest_arch}U,")
    lines.append(f"    .entry_count = {len(entries)}U,")
    lines.append(f'    .build_info  = "{build_info}",')
    lines.append("    .entries     = g_native_entries,")
    lines.append("};")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="LEMU Post-Run Hardware Native-izer v4")
    ap.add_argument("--profile", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--include-dir", default="include")
    ap.add_argument("--cc", default=os.environ.get("CC", "gcc"))
    ap.add_argument("--portable", action="store_true")
    ap.add_argument("--keep-c", default="")
    args = ap.parse_args()

    host_arch, host_name = detect_host_arch()
    total = guest_arch = 0
    seen = set()
    lifted: list[dict] = []

    with open(args.profile, "r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            total += 1
            key = (rec["hash_lo"], rec["hash_hi"])
            if key in seen:
                continue
            seen.add(key)

            ga = int(rec["guest_arch"])
            if guest_arch == 0:
                guest_arch = ga
            raw = bytes.fromhex(rec["bytes"])

            res = None
            if ga == LEMU_ARCH_AARCH64:
                res = lift_aarch64_block(raw)
            elif ga == LEMU_ARCH_X86_64:
                res = lift_x86_64_block(raw)
            elif ga == LEMU_ARCH_RISCV64:
                res = lift_riscv64_block(raw)

            if res is not None:
                res["hash_lo"] = rec["hash_lo"]
                res["hash_hi"] = rec["hash_hi"]
                res["guest_size"] = int(rec["guest_size"])
                res["flags"] = int(rec.get("flags", 0))
                lifted.append(res)

    if not lifted:
        print(f"[lemu-nativeize] scanned {total} blocks, 0 eligible", file=sys.stderr)
        return 0

    tune_flag = ""
    if not args.portable:
        tune_flag = "-march=native" if host_arch == LEMU_ARCH_X86_64 else "-mcpu=native"

    build_info = f"{host_name}-O3{'-native' if tune_flag else '-portable'}-v4"
    c_code = generate_c_source(lifted, host_arch, guest_arch, build_info)

    with tempfile.TemporaryDirectory(prefix="lemu-native-") as tmpdir:
        c_path = args.keep_c if args.keep_c else os.path.join(tmpdir, "lemu_native_gen.c")
        with open(c_path, "w", encoding="utf-8") as cf:
            cf.write(c_code)

        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        cmd = [args.cc, "-O3", "-shared", "-fPIC", f"-I{args.include_dir}"]
        if tune_flag:
            cmd.append(tune_flag)
        cmd += [c_path, "-o", args.out]
        subprocess.run(cmd, check=True)

    so_kb = os.path.getsize(args.out) / 1024.0
    loops = sum(1 for e in lifted if e["loop_cond"])
    print(f"[lemu-nativeize] ready: {args.out} ({so_kb:.1f} KB, {len(lifted)} blocks, {loops} coalesced loops)",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
