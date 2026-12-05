#!/usr/bin/env python3
"""
LEMU Hardware Native-izer v6 (lemu-nativeize.py)

Post-precompile / post-run Tier-2 optimizer supporting:
  - Guest Architectures: AArch64, x86_64 (exact EFLAGS + REP MOVS/STOS native
    memcpy/memset + PUSH/POP/CALL/RET), and RISC-V 64 (RV64I/M)
  - Multi-Block Superblock Inlining (chains consecutive unconditional-jump TBs
    into a single native C function, eliminating cpu_exec_loop round-trips)
  - Memory-Aware Coalesced Tight Self-Loops (AArch64 CBZ/CBNZ & CMP/SUBS+B.cond,
    x86_64 JNZ/JZ, RV64 BNE) with per-iteration rollback on TLB miss
  - AArch64 Post/Pre-index LDR/STR & LDRB/STRB, LDP/STP
  - Hardware SIMD, Vector FP32 & Crypto 1-to-1 Mapping (NEON/AES/CRC32 <-> SSE/FMA/AES-NI)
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


def lift_aarch64_block(raw: bytes, block_pc: int = 0) -> dict | None:
    if len(raw) == 0 or (len(raw) % 4) != 0:
        return None

    stmts: list[str] = []
    n_insns = len(raw) // 4
    pc_updated = False
    uses_mem = False
    saw_store = False
    has_arm_cmp = False
    loop_cond: str | None = None
    static_next_pc: int | None = None
    i = 0

    def r_read(reg: int) -> str:
        return "0ULL" if reg == 31 else f"g[{reg}]"

    def r_write(reg: int, expr: str) -> str:
        return f"(void)({expr});" if reg == 31 else f"g[{reg}] = ({expr});"

    while i < n_insns:
        insn = struct.unpack_from("<I", raw, i * 4)[0]

        if insn == 0xD503201F:  # NOP
            i += 1; continue

        # Fused ARMv8 Crypto: AESE + AESMC
        if (insn & 0xFFFFFC00) == 0x4E284800 and (i + 1) < n_insns:
            next_insn = struct.unpack_from("<I", raw, (i + 1) * 4)[0]
            rd, rn = insn & 31, (insn >> 5) & 31
            if (next_insn & 0xFFFFFC00) == 0x4E286800:
                if (next_insn & 31) == rd and ((next_insn >> 5) & 31) == rd:
                    stmts.append(f"lemu_arm64_aese_aesmc(v[{rd}], v[{rn}]);")
                    i += 2; continue

        # ARMv8 CRC32CX Wd, Wn, Xm
        if (insn & 0xFFE0FC00) == 0x9AC05C00:
            rm, rn, rd = (insn >> 16) & 31, (insn >> 5) & 31, insn & 31
            stmts.append(r_write(rd, f"(uint64_t)lemu_crc32c_u64((uint32_t){r_read(rn)}, {r_read(rm)})"))
            i += 1; continue

        # NEON 128-bit Vector FP32
        if (insn & 0xFFE0FC00) == 0x4E20D400:
            stmts.append(f"lemu_v128_fadd_f32(v[{insn & 31}], v[{(insn >> 5) & 31}], v[{(insn >> 16) & 31}]);")
            i += 1; continue
        if (insn & 0xFFE0FC00) == 0x6E20DC00:
            stmts.append(f"lemu_v128_fmul_f32(v[{insn & 31}], v[{(insn >> 5) & 31}], v[{(insn >> 16) & 31}]);")
            i += 1; continue
        if (insn & 0xFFE0FC00) == 0x4E20CC00:
            stmts.append(f"lemu_v128_fmla_f32(v[{insn & 31}], v[{(insn >> 5) & 31}], v[{(insn >> 16) & 31}]);")
            i += 1; continue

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

        # ADRP Xd, #imm
        if (insn & 0x9F000000) == 0x90000000:
            immlo, immhi, rd = (insn >> 29) & 3, (insn >> 5) & 0x7FFFF, insn & 31
            imm21 = sign_extend((immhi << 2) | immlo, 21) << 12
            stmts.append(r_write(rd, f"(((*cpu->pc + {i * 4}ULL) & ~0xfffULL) + (uint64_t){imm21}LL)"))
            i += 1; continue

        # Post-index / Pre-index LDR/STR Xt (64-bit) & LDRB/STRB Wt (8-bit)
        # LDR Xt, [Xn], #simm9 (0xF8400400) / Pre-index (0xF8400C00)
        if (insn & 0xFFE00400) == 0xF8400400 and ((insn >> 10) & 3) in (1, 3):
            if saw_store: return None
            simm9 = sign_extend((insn >> 12) & 0x1FF, 9)
            rn, rt = (insn >> 5) & 31, insn & 31
            is_pre = ((insn >> 10) & 3) == 3
            uses_mem = True
            if is_pre:
                stmts.append(f"{{ uint64_t ea = (uint64_t)((int64_t)g[{rn}] + {simm9}LL); void *hp = lemu_fast_ram_ptr(cpu, &pcache, ea, 8, false); if (!hp) goto mem_abort; uint64_t tmp; memcpy(&tmp, hp, 8); g[{rn}] = ea; {r_write(rt, 'tmp')} }}")
            else:
                stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[{rn}], 8, false); if (!hp) goto mem_abort; uint64_t tmp; memcpy(&tmp, hp, 8); g[{rn}] = (uint64_t)((int64_t)g[{rn}] + {simm9}LL); {r_write(rt, 'tmp')} }}")
            i += 1; continue

        # STR Xt, [Xn], #simm9 (0xF8000400) / Pre-index (0xF8000C00)
        if (insn & 0xFFE00400) == 0xF8000400 and ((insn >> 10) & 3) in (1, 3):
            simm9 = sign_extend((insn >> 12) & 0x1FF, 9)
            rn, rt = (insn >> 5) & 31, insn & 31
            is_pre = ((insn >> 10) & 3) == 3
            uses_mem = saw_store = True
            if is_pre:
                stmts.append(f"{{ uint64_t ea = (uint64_t)((int64_t)g[{rn}] + {simm9}LL); void *hp = lemu_fast_ram_ptr(cpu, &pcache, ea, 8, true); if (!hp) goto mem_abort; uint64_t tmp = {r_read(rt)}; memcpy(hp, &tmp, 8); g[{rn}] = ea; }}")
            else:
                stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[{rn}], 8, true); if (!hp) goto mem_abort; uint64_t tmp = {r_read(rt)}; memcpy(hp, &tmp, 8); g[{rn}] = (uint64_t)((int64_t)g[{rn}] + {simm9}LL); }}")
            i += 1; continue

        # Post-index LDRB Wt, [Xn], #simm9 (0x38400400) & STRB Wt, [Xn], #simm9 (0x38000400)
        if (insn & 0xFFE00C00) == 0x38400400:
            if saw_store: return None
            simm9, rn, rt = sign_extend((insn >> 12) & 0x1FF, 9), (insn >> 5) & 31, insn & 31
            uses_mem = True
            stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[{rn}], 1, false); if (!hp) goto mem_abort; uint8_t b = *(uint8_t *)hp; g[{rn}] = (uint64_t)((int64_t)g[{rn}] + {simm9}LL); {r_write(rt, '(uint64_t)b')} }}")
            i += 1; continue
        if (insn & 0xFFE00C00) == 0x38000400:
            simm9, rn, rt = sign_extend((insn >> 12) & 0x1FF, 9), (insn >> 5) & 31, insn & 31
            uses_mem = saw_store = True
            stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[{rn}], 1, true); if (!hp) goto mem_abort; *(uint8_t *)hp = (uint8_t){r_read(rt)}; g[{rn}] = (uint64_t)((int64_t)g[{rn}] + {simm9}LL); }}")
            i += 1; continue

        # LDP / STP Xt1, Xt2, [Xn, #imm]
        if (insn & 0xFFC00000) == 0xA9400000:
            if saw_store: return None
            imm7 = sign_extend((insn >> 15) & 0x7F, 7) * 8
            rt2, rn, rt1 = (insn >> 10) & 31, (insn >> 5) & 31, insn & 31
            uses_mem = True
            stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, (uint64_t)((int64_t)g[{rn}] + {imm7}LL), 16, false); if (!hp) goto mem_abort; uint64_t t1, t2; memcpy(&t1, hp, 8); memcpy(&t2, (uint8_t *)hp + 8, 8); {r_write(rt1, 't1')} {r_write(rt2, 't2')} }}")
            i += 1; continue
        if (insn & 0xFFC00000) == 0xA9000000:
            imm7 = sign_extend((insn >> 15) & 0x7F, 7) * 8
            rt2, rn, rt1 = (insn >> 10) & 31, (insn >> 5) & 31, insn & 31
            uses_mem = saw_store = True
            stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, (uint64_t)((int64_t)g[{rn}] + {imm7}LL), 16, true); if (!hp) goto mem_abort; uint64_t t1 = {r_read(rt1)}, t2 = {r_read(rt2)}; memcpy(hp, &t1, 8); memcpy((uint8_t *)hp + 8, &t2, 8); }}")
            i += 1; continue

        # Unsigned offset LDR/STR (8/32/64/128-bit)
        if (insn & 0xFFC00000) == 0x39400000:
            if saw_store: return None
            imm12, rn, rt = (insn >> 10) & 0xFFF, (insn >> 5) & 31, insn & 31; uses_mem = True
            stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[{rn}] + {imm12}ULL, 1, false); if (!hp) goto mem_abort; uint8_t b = *(uint8_t *)hp; {r_write(rt, '(uint64_t)b')} }}")
            i += 1; continue
        if (insn & 0xFFC00000) == 0x39000000:
            imm12, rn, rt = (insn >> 10) & 0xFFF, (insn >> 5) & 31, insn & 31; uses_mem = saw_store = True
            stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[{rn}] + {imm12}ULL, 1, true); if (!hp) goto mem_abort; *(uint8_t *)hp = (uint8_t){r_read(rt)}; }}")
            i += 1; continue
        if (insn & 0xFFC00000) == 0xB9400000:
            if saw_store: return None
            imm12, rn, rt = ((insn >> 10) & 0xFFF) * 4, (insn >> 5) & 31, insn & 31; uses_mem = True
            stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[{rn}] + {imm12}ULL, 4, false); if (!hp) goto mem_abort; uint32_t w; memcpy(&w, hp, 4); {r_write(rt, '(uint64_t)w')} }}")
            i += 1; continue
        if (insn & 0xFFC00000) == 0xB9000000:
            imm12, rn, rt = ((insn >> 10) & 0xFFF) * 4, (insn >> 5) & 31, insn & 31; uses_mem = saw_store = True
            stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[{rn}] + {imm12}ULL, 4, true); if (!hp) goto mem_abort; uint32_t w = (uint32_t){r_read(rt)}; memcpy(hp, &w, 4); }}")
            i += 1; continue
        if (insn & 0xFFC00000) == 0xF9400000:
            if saw_store: return None
            imm12, rn, rt = ((insn >> 10) & 0xFFF) * 8, (insn >> 5) & 31, insn & 31; uses_mem = True
            stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[{rn}] + {imm12}ULL, 8, false); if (!hp) goto mem_abort; uint64_t tmp; memcpy(&tmp, hp, 8); {r_write(rt, 'tmp')} }}")
            i += 1; continue
        if (insn & 0xFFC00000) == 0xF9000000:
            imm12, rn, rt = ((insn >> 10) & 0xFFF) * 8, (insn >> 5) & 31, insn & 31; uses_mem = saw_store = True
            stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[{rn}] + {imm12}ULL, 8, true); if (!hp) goto mem_abort; uint64_t tmp = {r_read(rt)}; memcpy(hp, &tmp, 8); }}")
            i += 1; continue
        if (insn & 0xFFC00000) == 0x3DC00000:
            if saw_store: return None
            imm12, rn, rt = ((insn >> 10) & 0xFFF) * 16, (insn >> 5) & 31, insn & 31; uses_mem = True
            stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[{rn}] + {imm12}ULL, 16, false); if (!hp) goto mem_abort; memcpy(v[{rt}], hp, 16); }}")
            i += 1; continue
        if (insn & 0xFFC00000) == 0x3D800000:
            imm12, rn, rt = ((insn >> 10) & 0xFFF) * 16, (insn >> 5) & 31, insn & 31; uses_mem = saw_store = True
            stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[{rn}] + {imm12}ULL, 16, true); if (!hp) goto mem_abort; memcpy(hp, v[{rt}], 16); }}")
            i += 1; continue

        # SUBS / CMP (64-bit imm: 0xF1000000) when followed by B.cond at end of TB
        if (insn & 0xFF800000) == 0xF1000000 and (i + 1) == n_insns - 1:
            sh, imm12 = (insn >> 22) & 1, ((insn >> 10) & 0xFFF)
            imm = imm12 << (12 if sh else 0)
            rn, rd = (insn >> 5) & 31, insn & 31
            stmts.append(f"_cmp_a = {r_read(rn)}; _cmp_b = {imm}ULL;")
            if rd != 31:
                stmts.append(f"g[{rd}] = _cmp_a - _cmp_b;")
            has_arm_cmp = True; i += 1; continue

        # SUBS / CMP (64-bit reg: 0xEB000000, unshifted) when followed by B.cond at end of TB
        if (insn & 0xFFE0FC00) == 0xEB000000 and (i + 1) == n_insns - 1:
            rm, rn, rd = (insn >> 16) & 31, (insn >> 5) & 31, insn & 31
            stmts.append(f"_cmp_a = {r_read(rn)}; _cmp_b = {r_read(rm)};")
            if rd != 31:
                stmts.append(f"g[{rd}] = _cmp_a - _cmp_b;")
            has_arm_cmp = True; i += 1; continue

        # B.cond self-loop targeting offset 0 (after SUBS/CMP)
        if (insn & 0xFF000010) == 0x54000000 and i == n_insns - 1 and has_arm_cmp:
            imm19 = sign_extend((insn >> 5) & 0x7FFFF, 19)
            cond = insn & 0xF
            cond_map = {
                0x0: "(_cmp_a == _cmp_b)",           # EQ
                0x1: "(_cmp_a != _cmp_b)",           # NE
                0x2: "(_cmp_a >= _cmp_b)",           # CS/HS
                0x3: "(_cmp_a < _cmp_b)",            # CC/LO
                0x8: "(_cmp_a > _cmp_b)",            # HI
                0x9: "(_cmp_a <= _cmp_b)",           # LS
                0xA: "((int64_t)_cmp_a >= (int64_t)_cmp_b)",  # GE
                0xB: "((int64_t)_cmp_a < (int64_t)_cmp_b)",   # LT
                0xC: "((int64_t)_cmp_a > (int64_t)_cmp_b)",   # GT
                0xD: "((int64_t)_cmp_a <= (int64_t)_cmp_b)",  # LE
            }
            if (i + imm19) == 0 and cond in cond_map:
                loop_cond = cond_map[cond]
                pc_updated = True; i += 1; continue
            return None

        # ADD / SUB (64-bit immediate)
        if (insn & 0xBF800000) == 0x91000000:
            is_sub, sh = (insn >> 30) & 1, (insn >> 22) & 1
            imm12 = ((insn >> 10) & 0xFFF) << (12 if sh else 0)
            rn, rd = (insn >> 5) & 31, insn & 31
            stmts.append(f"g[{rd}] = g[{rn}] {'-' if is_sub else '+'} {imm12}ULL;")
            i += 1; continue

        # MOVZ / MOVK / MOVN
        if (insn & 0x9F800000) == 0x92800000:
            opc, hw, imm16, rd = (insn >> 29) & 3, (insn >> 21) & 3, (insn >> 5) & 0xFFFF, insn & 31
            shift = hw * 16
            if opc == 2: stmts.append(r_write(rd, f"({imm16}ULL << {shift})"))
            elif opc == 3:
                mask = ~(0xFFFF << shift) & 0xFFFFFFFFFFFFFFFF
                stmts.append(r_write(rd, f"(g[{rd}] & 0x{mask:016x}ULL) | ({imm16}ULL << {shift})"))
            elif opc == 0: stmts.append(r_write(rd, f"~({imm16}ULL << {shift})"))
            else: return None
            i += 1; continue

        # ADD / SUB shifted register
        if (insn & 0xBF200000) == 0x8B000000:
            is_sub, stype = (insn >> 30) & 1, (insn >> 22) & 3
            rm, imm6, rn, rd = (insn >> 16) & 31, (insn >> 10) & 63, (insn >> 5) & 31, insn & 31
            if stype == 3: return None
            rhs = r_read(rm)
            if imm6: rhs = [f"({rhs} << {imm6})", f"({rhs} >> {imm6})", f"((uint64_t)((int64_t){rhs} >> {imm6}))"][stype]
            stmts.append(r_write(rd, f"{r_read(rn)} {'-' if is_sub else '+'} {rhs}"))
            i += 1; continue

        # Logical shifted register
        if (insn & 0x9F000000) == 0x8A000000:
            opc, stype, n_bit = (insn >> 29) & 3, (insn >> 22) & 3, (insn >> 21) & 1
            rm, imm6, rn, rd = (insn >> 16) & 31, (insn >> 10) & 63, (insn >> 5) & 31, insn & 31
            if opc == 3 or stype == 3: return None
            rhs = r_read(rm)
            if imm6: rhs = [f"({rhs} << {imm6})", f"({rhs} >> {imm6})", f"((uint64_t)((int64_t){rhs} >> {imm6}))"][stype]
            if n_bit: rhs = f"(~{rhs})"
            stmts.append(r_write(rd, f"{r_read(rn)} {['&', '|', '^'][opc]} {rhs}"))
            i += 1; continue

        # MADD / MSUB / MUL
        if (insn & 0xFFE00000) == 0x9B000000:
            rm, o0, ra, rn, rd = (insn >> 16) & 31, (insn >> 15) & 1, (insn >> 10) & 31, (insn >> 5) & 31, insn & 31
            stmts.append(r_write(rd, f"{r_read(ra)} {'-' if o0 else '+'} ({r_read(rn)} * {r_read(rm)})"))
            i += 1; continue

        # CBZ / CBNZ self-loop
        if (insn & 0xFE000000) == 0xB4000000 and i == n_insns - 1:
            is_nz = (insn >> 24) & 1
            imm19 = sign_extend((insn >> 5) & 0x7FFFF, 19)
            rt = insn & 31
            if (i + imm19) == 0:
                loop_cond = f"({r_read(rt)} != 0ULL)" if is_nz else f"({r_read(rt)} == 0ULL)"
                pc_updated = True; i += 1; continue
            return None

        # B / BL imm26
        if (insn & 0x7C000000) == 0x14000000 and i == n_insns - 1:
            is_link = (insn >> 31) & 1
            imm26 = sign_extend(insn & 0x03FFFFFF, 26)
            delta = (i + imm26) * 4
            if is_link:
                stmts.append(f"g[30] = (*cpu->pc) + {(i + 1) * 4}ULL;")
            elif block_pc:
                static_next_pc = (block_pc + delta) & 0xFFFFFFFFFFFFFFFF
            stmts.append(f"next_pc = (uint64_t)((int64_t)(*cpu->pc) + {delta}LL);")
            pc_updated = True; i += 1; continue

        # RET Xn
        if (insn & 0xFFFFFC1F) == 0xD65F0000 and i == n_insns - 1:
            stmts.append(f"next_pc = {r_read((insn >> 5) & 31)};")
            pc_updated = True; i += 1; continue

        return None

    if not pc_updated:
        stmts.append(f"next_pc = (*cpu->pc) + {len(raw)}ULL;")
        if block_pc:
            static_next_pc = (block_pc + len(raw)) & 0xFFFFFFFFFFFFFFFF
    return {
        "stmts": stmts, "uses_mem": uses_mem, "saw_store": saw_store,
        "uses_eflags": False, "has_arm_cmp": has_arm_cmp,
        "loop_cond": loop_cond, "fallthrough_size": len(raw),
        "static_next_pc": static_next_pc,
    }


def lift_x86_64_block(raw: bytes, block_pc: int = 0) -> dict | None:
    if len(raw) == 0:
        return None
    stmts: list[str] = []
    pos, n = 0, len(raw)
    uses_mem = saw_store = uses_eflags = pc_updated = False
    loop_cond: str | None = None
    static_next_pc: int | None = None

    while pos < n:
        b = raw[pos]
        if b == 0x90:  # NOP
            pos += 1; continue

        # REP MOVSB (F3 A4) & REP STOSB (F3 AA) & REP MOVSQ (F3 48 A5) & REP STOSQ (F3 48 AB)
        if b == 0xF3 and pos + 1 < n:
            if raw[pos + 1] == 0xA4:  # REP MOVSB -> native memmove()
                if saw_store: return None
                uses_mem = saw_store = True
                stmts.append(
                    "{ if (g[1] > 0ULL) { "
                    "if (cpu->df != 1 || g[1] > 4096ULL) goto mem_abort; "
                    "void *sp = lemu_fast_ram_ptr(cpu, &pcache, g[6], (uint32_t)g[1], false); "
                    "void *dp = lemu_fast_ram_ptr(cpu, &pcache, g[7], (uint32_t)g[1], true); "
                    "if (!sp || !dp) goto mem_abort; "
                    "memmove(dp, sp, (size_t)g[1]); g[6] += g[1]; g[7] += g[1]; g[1] = 0ULL; } }"
                )
                pos += 2; continue
            if raw[pos + 1] == 0xAA:  # REP STOSB -> native memset()
                uses_mem = saw_store = True
                stmts.append(
                    "{ if (g[1] > 0ULL) { "
                    "if (cpu->df != 1 || g[1] > 4096ULL) goto mem_abort; "
                    "void *dp = lemu_fast_ram_ptr(cpu, &pcache, g[7], (uint32_t)g[1], true); "
                    "if (!dp) goto mem_abort; "
                    "memset(dp, (int)(g[0] & 0xffULL), (size_t)g[1]); g[7] += g[1]; g[1] = 0ULL; } }"
                )
                pos += 2; continue
            if pos + 2 < n and raw[pos + 1] == 0x48 and raw[pos + 2] == 0xA5:  # REP MOVSQ
                if saw_store: return None
                uses_mem = saw_store = True
                stmts.append(
                    "{ if (g[1] > 0ULL) { "
                    "if (cpu->df != 1 || g[1] > 512ULL) goto mem_abort; "
                    "uint32_t nb = (uint32_t)(g[1] * 8ULL); "
                    "void *sp = lemu_fast_ram_ptr(cpu, &pcache, g[6], nb, false); "
                    "void *dp = lemu_fast_ram_ptr(cpu, &pcache, g[7], nb, true); "
                    "if (!sp || !dp) goto mem_abort; "
                    "memmove(dp, sp, nb); g[6] += nb; g[7] += nb; g[1] = 0ULL; } }"
                )
                pos += 3; continue
            if pos + 2 < n and raw[pos + 1] == 0x48 and raw[pos + 2] == 0xAB:  # REP STOSQ
                uses_mem = saw_store = True
                stmts.append(
                    "{ if (g[1] > 0ULL) { "
                    "if (cpu->df != 1 || g[1] > 512ULL) goto mem_abort; "
                    "uint32_t nb = (uint32_t)(g[1] * 8ULL); "
                    "uint64_t *dp = (uint64_t *)lemu_fast_ram_ptr(cpu, &pcache, g[7], nb, true); "
                    "if (!dp) goto mem_abort; "
                    "for (uint64_t _k = 0; _k < g[1]; _k++) dp[_k] = g[0]; "
                    "g[7] += nb; g[1] = 0ULL; } }"
                )
                pos += 3; continue

        # PUSH r64 (50..57) & POP r64 (58..5F)
        if 0x50 <= b <= 0x57:
            uses_mem = saw_store = True
            reg = b - 0x50
            stmts.append(f"{{ uint64_t sp = g[4] - 8ULL; void *hp = lemu_fast_ram_ptr(cpu, &pcache, sp, 8, true); if (!hp) goto mem_abort; memcpy(hp, &g[{reg}], 8); g[4] = sp; }}")
            pos += 1; continue
        if 0x58 <= b <= 0x5F:
            if saw_store: return None
            uses_mem = True
            reg = b - 0x58
            stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[4], 8, false); if (!hp) goto mem_abort; memcpy(&g[{reg}], hp, 8); g[4] += 8ULL; }}")
            pos += 1; continue

        # CALL rel32 (E8) & RET (C3) at end of TB
        if b == 0xE8 and pos + 5 == n:
            rel32 = sign_extend(struct.unpack_from("<I", raw, pos + 1)[0], 32)
            uses_mem = saw_store = True
            stmts.append(
                f"{{ uint64_t sp = g[4] - 8ULL, ret_ip = (*cpu->pc) + {pos + 5}ULL; "
                f"void *hp = lemu_fast_ram_ptr(cpu, &pcache, sp, 8, true); if (!hp) goto mem_abort; "
                f"memcpy(hp, &ret_ip, 8); g[4] = sp; "
                f"next_pc = (uint64_t)((int64_t)(*cpu->pc) + {pos + 5 + rel32}LL); }}"
            )
            pc_updated = True; pos += 5; continue
        if b == 0xC3 and pos + 1 == n:
            if saw_store: return None
            uses_mem = True
            stmts.append(
                "{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[4], 8, false); "
                "if (!hp) goto mem_abort; memcpy(&next_pc, hp, 8); g[4] += 8ULL; }"
            )
            pc_updated = True; pos += 1; continue

        # MOV r32, imm32 (B8..BF)
        if 0xB8 <= b <= 0xBF and pos + 5 <= n:
            imm32 = struct.unpack_from("<I", raw, pos + 1)[0]
            stmts.append(f"g[{b - 0xB8}] = 0x{imm32:08x}ULL;")
            pos += 5; continue

        # XOR r32, r32 (31 mod==3)
        if b == 0x31 and pos + 2 <= n:
            modrm = raw[pos + 1]
            if (modrm >> 6) == 3:
                src, dst = (modrm >> 3) & 7, modrm & 7
                uses_eflags = True
                stmts.append(f"{{ uint64_t r = (uint32_t)g[{dst}] ^ (uint32_t)g[{src}]; g[{dst}] = r; ef = lemu_x86_flags_logic64(r); }}")
                pos += 2; continue

        # MOV r32, r32 (89/8B mod==3)
        if b in (0x89, 0x8B) and pos + 2 <= n:
            modrm = raw[pos + 1]
            if (modrm >> 6) == 3:
                r1, r2 = (modrm >> 3) & 7, modrm & 7
                dst, src = (r2, r1) if b == 0x89 else (r1, r2)
                stmts.append(f"g[{dst}] = (uint32_t)g[{src}];")
                pos += 2; continue

        # JMP rel8 / rel32
        if b == 0xEB and pos + 2 == n:
            rel8 = sign_extend(raw[pos + 1], 8)
            delta = pos + 2 + rel8
            stmts.append(f"next_pc = (uint64_t)((int64_t)(*cpu->pc) + {delta}LL);")
            if block_pc: static_next_pc = (block_pc + delta) & 0xFFFFFFFFFFFFFFFF
            pc_updated = True; pos += 2; continue
        if b == 0xE9 and pos + 5 == n:
            rel32 = sign_extend(struct.unpack_from("<I", raw, pos + 1)[0], 32)
            delta = pos + 5 + rel32
            stmts.append(f"next_pc = (uint64_t)((int64_t)(*cpu->pc) + {delta}LL);")
            if block_pc: static_next_pc = (block_pc + delta) & 0xFFFFFFFFFFFFFFFF
            pc_updated = True; pos += 5; continue

        # JZ / JNZ tight self-loop
        if b in (0x74, 0x75) and pos + 2 == n and uses_eflags:
            rel8 = sign_extend(raw[pos + 1], 8)
            if (pos + 2 + rel8) == 0:
                loop_cond = "((ef & 0x40ULL) == 0ULL)" if b == 0x75 else "((ef & 0x40ULL) != 0ULL)"
                pc_updated = True; pos += 2; continue
            return None

        # SSE FP32 ADDPS / MULPS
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
            p = pos + 1; rex_r = rex_b = 0
            if 0x40 <= raw[p] <= 0x4F:
                rex_r, rex_b = ((raw[p] >> 2) & 1) << 3, (raw[p] & 1) << 3; p += 1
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

        # REX.W 64-bit instructions
        if 0x48 <= b <= 0x4F and pos + 1 < n:
            rex_r, rex_b, op = ((b >> 2) & 1) << 3, (b & 1) << 3, raw[pos + 1]

            if 0xB8 <= op <= 0xBF and pos + 10 <= n:
                imm64 = struct.unpack_from("<Q", raw, pos + 2)[0]
                stmts.append(f"g[{rex_b | (op - 0xB8)}] = 0x{imm64:016x}ULL;")
                pos += 10; continue

            # MOVSXD r64, r32 (48/49/4C/4D 63 mod==3)
            if op == 0x63 and pos + 3 <= n:
                modrm = raw[pos + 2]
                if (modrm >> 6) == 3:
                    dst, src = rex_r | ((modrm >> 3) & 7), rex_b | (modrm & 7)
                    stmts.append(f"g[{dst}] = (uint64_t)(int64_t)(int32_t)g[{src}];")
                    pos += 3; continue

            # MOVZX r64, r8 (48.. 0F B6 mod==3)
            if op == 0x0F and pos + 4 <= n and raw[pos + 2] == 0xB6:
                modrm = raw[pos + 3]
                if (modrm >> 6) == 3:
                    dst, src = rex_r | ((modrm >> 3) & 7), rex_b | (modrm & 7)
                    stmts.append(f"g[{dst}] = (uint64_t)(uint8_t)g[{src}];")
                    pos += 4; continue

            # LEA r64, [base + disp]
            if op == 0x8D and pos + 3 <= n:
                modrm = raw[pos + 2]; mod, dst, rm = modrm >> 6, rex_r | ((modrm >> 3) & 7), modrm & 7; src = rex_b | rm
                if mod == 0 and rm not in (4, 5): stmts.append(f"g[{dst}] = g[{src}];"); pos += 3; continue
                if mod == 1 and rm != 4 and pos + 4 <= n:
                    stmts.append(f"g[{dst}] = (uint64_t)((int64_t)g[{src}] + {sign_extend(raw[pos + 3], 8)}LL);"); pos += 4; continue
                if mod == 2 and rm != 4 and pos + 7 <= n:
                    stmts.append(f"g[{dst}] = (uint64_t)((int64_t)g[{src}] + {sign_extend(struct.unpack_from('<I', raw, pos + 3)[0], 32)}LL);"); pos += 7; continue

            # MOV r/m64, r64 & MOV r64, r/m64
            if op == 0x89 and pos + 3 <= n:
                modrm = raw[pos + 2]; mod, src, rm = modrm >> 6, rex_r | ((modrm >> 3) & 7), modrm & 7; dst = rex_b | rm
                if mod == 3: stmts.append(f"g[{dst}] = g[{src}];"); pos += 3; continue
                if mod == 0 and rm not in (4, 5):
                    uses_mem = saw_store = True
                    stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[{dst}], 8, true); if (!hp) goto mem_abort; memcpy(hp, &g[{src}], 8); }}")
                    pos += 3; continue
                if mod == 1 and rm != 4 and pos + 4 <= n:
                    uses_mem = saw_store = True
                    stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, (uint64_t)((int64_t)g[{dst}] + {sign_extend(raw[pos + 3], 8)}LL), 8, true); if (!hp) goto mem_abort; memcpy(hp, &g[{src}], 8); }}")
                    pos += 4; continue
            if op == 0x8B and pos + 3 <= n:
                modrm = raw[pos + 2]; mod, dst, rm = modrm >> 6, rex_r | ((modrm >> 3) & 7), modrm & 7; src = rex_b | rm
                if mod == 3: stmts.append(f"g[{dst}] = g[{src}];"); pos += 3; continue
                if mod == 0 and rm not in (4, 5) and not saw_store:
                    uses_mem = True
                    stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, g[{src}], 8, false); if (!hp) goto mem_abort; memcpy(&g[{dst}], hp, 8); }}")
                    pos += 3; continue
                if mod == 1 and rm != 4 and pos + 4 <= n and not saw_store:
                    uses_mem = True
                    stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, (uint64_t)((int64_t)g[{src}] + {sign_extend(raw[pos + 3], 8)}LL), 8, false); if (!hp) goto mem_abort; memcpy(&g[{dst}], hp, 8); }}")
                    pos += 4; continue

            # ALU r64, r64 with exact EFLAGS
            if op in (0x01, 0x09, 0x21, 0x29, 0x31, 0x39, 0x85) and pos + 3 <= n:
                modrm = raw[pos + 2]
                if (modrm >> 6) == 3:
                    src, dst = rex_r | ((modrm >> 3) & 7), rex_b | (modrm & 7)
                    uses_eflags = True
                    if op == 0x01: stmts.append(f"{{ uint64_t a = g[{dst}], b = g[{src}], r = a + b; g[{dst}] = r; ef = lemu_x86_flags_add64(a, b, r); }}")
                    elif op == 0x29: stmts.append(f"{{ uint64_t a = g[{dst}], b = g[{src}], r = a - b; g[{dst}] = r; ef = lemu_x86_flags_sub64(a, b, r); }}")
                    elif op == 0x39: stmts.append(f"{{ uint64_t a = g[{dst}], b = g[{src}], r = a - b; ef = lemu_x86_flags_sub64(a, b, r); }}")
                    elif op == 0x85: stmts.append(f"ef = lemu_x86_flags_logic64(g[{dst}] & g[{src}]);")
                    else: stmts.append(f"{{ uint64_t r = g[{dst}] {({0x09:'|',0x21:'&',0x31:'^'}[op])} g[{src}]; g[{dst}] = r; ef = lemu_x86_flags_logic64(r); }}")
                    pos += 3; continue

            # ALU r64, imm8
            if op == 0x83 and pos + 4 <= n:
                modrm = raw[pos + 2]
                if (modrm >> 6) == 3:
                    ext, dst = (modrm >> 3) & 7, rex_b | (modrm & 7)
                    imm = sign_extend(raw[pos + 3], 8)
                    if ext in (0, 1, 4, 5, 6, 7):
                        uses_eflags = True
                        if ext == 0: stmts.append(f"{{ uint64_t a = g[{dst}], b = (uint64_t){imm}LL, r = a + b; g[{dst}] = r; ef = lemu_x86_flags_add64(a, b, r); }}")
                        elif ext == 5: stmts.append(f"{{ uint64_t a = g[{dst}], b = (uint64_t){imm}LL, r = a - b; g[{dst}] = r; ef = lemu_x86_flags_sub64(a, b, r); }}")
                        elif ext == 7: stmts.append(f"{{ uint64_t a = g[{dst}], b = (uint64_t){imm}LL, r = a - b; ef = lemu_x86_flags_sub64(a, b, r); }}")
                        else: stmts.append(f"{{ uint64_t r = g[{dst}] {({1:'|',4:'&',6:'^'}[ext])} (uint64_t){imm}LL; g[{dst}] = r; ef = lemu_x86_flags_logic64(r); }}")
                        pos += 4; continue

            # INC / DEC r64
            if op == 0xFF and pos + 3 <= n:
                modrm = raw[pos + 2]
                if (modrm >> 6) == 3 and ((modrm >> 3) & 7) in (0, 1):
                    ext, dst = (modrm >> 3) & 7, rex_b | (modrm & 7); uses_eflags = True
                    if ext == 0: stmts.append(f"{{ uint64_t a = g[{dst}], r = a + 1ULL; g[{dst}] = r; ef = (ef & 1ULL) | (lemu_x86_flags_add64(a, 1ULL, r) & ~1ULL); }}")
                    else: stmts.append(f"{{ uint64_t a = g[{dst}], r = a - 1ULL; g[{dst}] = r; ef = (ef & 1ULL) | (lemu_x86_flags_sub64(a, 1ULL, r) & ~1ULL); }}")
                    pos += 3; continue

            # Shifts & Rotates r64, imm8
            if op == 0xC1 and pos + 4 <= n:
                modrm = raw[pos + 2]
                if (modrm >> 6) == 3:
                    ext, dst, cnt = (modrm >> 3) & 7, rex_b | (modrm & 7), raw[pos + 3] & 63
                    if ext == 0: stmts.append(f"g[{dst}] = lemu_rol64(g[{dst}], {cnt}U);"); pos += 4; continue
                    elif ext == 1: stmts.append(f"g[{dst}] = lemu_ror64(g[{dst}], {cnt}U);"); pos += 4; continue
                    elif ext == 4 and cnt > 0: uses_eflags = True; stmts.append(f"{{ uint64_t r = g[{dst}] << {cnt}U; g[{dst}] = r; ef = lemu_x86_flags_logic64(r); }}"); pos += 4; continue
                    elif ext == 5 and cnt > 0: uses_eflags = True; stmts.append(f"{{ uint64_t r = g[{dst}] >> {cnt}U; g[{dst}] = r; ef = lemu_x86_flags_logic64(r); }}"); pos += 4; continue

            # IMUL r64, r/m64
            if op == 0x0F and pos + 4 <= n and raw[pos + 2] == 0xAF:
                modrm = raw[pos + 3]
                if (modrm >> 6) == 3:
                    stmts.append(f"g[{rex_r | ((modrm >> 3) & 7)}] *= g[{rex_b | (modrm & 7)}];")
                    pos += 4; continue

        return None

    if not pc_updated:
        stmts.append(f"next_pc = (*cpu->pc) + {n}ULL;")
        if block_pc: static_next_pc = (block_pc + n) & 0xFFFFFFFFFFFFFFFF
    return {
        "stmts": stmts, "uses_mem": uses_mem, "saw_store": saw_store,
        "uses_eflags": uses_eflags, "has_arm_cmp": False,
        "loop_cond": loop_cond, "fallthrough_size": n,
        "static_next_pc": static_next_pc,
    }


def lift_riscv64_block(raw: bytes, block_pc: int = 0) -> dict | None:
    if len(raw) == 0 or (len(raw) % 4) != 0:
        return None
    stmts: list[str] = []
    n_insns = len(raw) // 4
    uses_mem = saw_store = pc_updated = False
    loop_cond: str | None = None
    static_next_pc: int | None = None

    def r_read(reg: int) -> str:
        return "0ULL" if reg == 0 else f"g[{reg}]"

    def r_write(reg: int, expr: str) -> str:
        return f"(void)({expr});" if reg == 0 else f"g[{reg}] = ({expr});"

    for i in range(n_insns):
        insn = struct.unpack_from("<I", raw, i * 4)[0]
        opcode, rd, f3, rs1, rs2, f7 = insn & 0x7F, (insn >> 7) & 31, (insn >> 12) & 7, (insn >> 15) & 31, (insn >> 20) & 31, (insn >> 25) & 0x7F

        if opcode == 0x13 and f3 in (0, 4, 6, 7):
            imm12 = sign_extend((insn >> 20) & 0xFFF, 12)
            stmts.append(r_write(rd, f"(uint64_t)((int64_t){r_read(rs1)} {({0:'+',4:'^',6:'|',7:'&'}[f3])} {imm12}LL)"))
            continue
        if opcode == 0x33:
            if f7 == 0x00 and f3 in (0, 4, 6, 7):
                stmts.append(r_write(rd, f"{r_read(rs1)} {({0:'+',4:'^',6:'|',7:'&'}[f3])} {r_read(rs2)}")); continue
            if f7 == 0x20 and f3 == 0:
                stmts.append(r_write(rd, f"{r_read(rs1)} - {r_read(rs2)}")); continue
            if f7 == 0x01 and f3 == 0:
                stmts.append(r_write(rd, f"{r_read(rs1)} * {r_read(rs2)}")); continue
            return None
        if opcode == 0x03 and f3 == 3:
            if saw_store: return None
            imm12 = sign_extend((insn >> 20) & 0xFFF, 12); uses_mem = True
            stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, (uint64_t)((int64_t){r_read(rs1)} + {imm12}LL), 8, false); if (!hp) goto mem_abort; uint64_t tmp; memcpy(&tmp, hp, 8); {r_write(rd, 'tmp')} }}")
            continue
        if opcode == 0x23 and f3 == 3:
            imm12 = sign_extend((((insn >> 25) & 0x7F) << 5) | ((insn >> 7) & 0x1F), 12); uses_mem = saw_store = True
            stmts.append(f"{{ void *hp = lemu_fast_ram_ptr(cpu, &pcache, (uint64_t)((int64_t){r_read(rs1)} + {imm12}LL), 8, true); if (!hp) goto mem_abort; uint64_t tmp = {r_read(rs2)}; memcpy(hp, &tmp, 8); }}")
            continue
        if opcode == 0x63 and f3 == 1 and i == n_insns - 1:
            imm13 = sign_extend((((insn >> 31) & 1) << 12) | (((insn >> 7) & 1) << 11) | (((insn >> 25) & 0x3F) << 5) | (((insn >> 8) & 0xF) << 1), 13)
            if (i * 4 + imm13) == 0:
                loop_cond = f"({r_read(rs1)} != {r_read(rs2)})"; pc_updated = True; continue
            return None
        if opcode == 0x67 and f3 == 0 and i == n_insns - 1:
            imm12 = sign_extend((insn >> 20) & 0xFFF, 12)
            stmts.append(f"uint64_t _tgt = ((uint64_t)((int64_t){r_read(rs1)} + {imm12}LL)) & ~1ULL;")
            if rd != 0: stmts.append(f"g[{rd}] = (*cpu->pc) + {(i + 1) * 4}ULL;")
            stmts.append("next_pc = _tgt;"); pc_updated = True; continue
        return None

    if not pc_updated:
        stmts.append(f"next_pc = (*cpu->pc) + {len(raw)}ULL;")
        if block_pc: static_next_pc = (block_pc + len(raw)) & 0xFFFFFFFFFFFFFFFF
    return {
        "stmts": stmts, "uses_mem": uses_mem, "saw_store": saw_store,
        "uses_eflags": False, "has_arm_cmp": False,
        "loop_cond": loop_cond, "fallthrough_size": len(raw),
        "static_next_pc": static_next_pc,
    }


def build_superblocks(entries: list[dict]) -> int:
    """
    Multi-Block Superblock Inlining:
    If block A (non-loop, non-mem) unconditionally jumps to block B (non-loop,
    non-mem) which is also in the lifted table at its exact static_next_pc,
    inline B directly into A (up to 4 blocks chained) to avoid cpu_exec_loop().
    """
    by_pc = {e["pc_int"]: e for e in entries if e.get("pc_int") and not e["loop_cond"] and not e["uses_mem"]}
    inlined = 0
    for e in entries:
        if e["loop_cond"] or e["uses_mem"] or not e.get("static_next_pc"):
            continue
        visited = {e["pc_int"]}
        cur_next = e["static_next_pc"]
        for _ in range(3):
            if cur_next in visited or cur_next not in by_pc:
                break
            nxt = by_pc[cur_next]
            visited.add(cur_next)
            # Replace trailing next_pc assignment with successor statements
            e["stmts"] = e["stmts"][:-1] + [f"*cpu->pc = 0x{cur_next:016x}ULL;"] + nxt["stmts"]
            e["uses_eflags"] = e["uses_eflags"] or nxt["uses_eflags"]
            e["has_arm_cmp"] = e["has_arm_cmp"] or nxt["has_arm_cmp"]
            cur_next = nxt.get("static_next_pc")
            inlined += 1
            if not cur_next:
                break
    return inlined


def generate_c_source(entries: list[dict], host_arch: int, guest_arch: int, build_info: str) -> str:
    n_gprs = 16 if guest_arch == LEMU_ARCH_X86_64 else 32
    n_vregs = 16 if guest_arch == LEMU_ARCH_X86_64 else (32 if guest_arch == LEMU_ARCH_AARCH64 else 0)

    lines = [
        "/* Auto-generated by lemu-nativeize.py v6 — Tier-2 Hardware-Native Module */",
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
        uses_eflags = e.get("uses_eflags", False)
        has_arm_cmp = e.get("has_arm_cmp", False)
        loop_cond = e["loop_cond"]
        uses_vec = n_vregs > 0 and any("v[" in st for st in e["stmts"])

        lines.append(f"static int {fn_name}(LemuNativeCpuView *cpu)")
        lines.append("{")
        if uses_eflags:
            lines.append("    if (!cpu->cc_src || !cpu->cc_op) return LEMU_NATIVE_FALLBACK;")
            lines.append("    uint64_t ef = (*cpu->cc_op == 0U) ? *cpu->cc_src : 0ULL;")
        if has_arm_cmp:
            lines.append("    uint64_t _cmp_a = 0, _cmp_b = 0;")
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
                if uses_eflags: lines.append("    uint64_t _snap_ef = ef;")
                if uses_vec: lines.append(f"    uint8_t _snap_v[{n_vregs}][16];")
            lines.append("    for (; _iter < 65536U; _iter++) {")
            if uses_mem:
                lines.append("        memcpy(_snap_g, g, sizeof(g));")
                if uses_eflags: lines.append("        _snap_ef = ef;")
                if uses_vec: lines.append("        memcpy(_snap_v, v, sizeof(v));")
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
        if uses_eflags:
            lines.append("    *cpu->cc_src = ef;")
            lines.append("    *cpu->cc_op = 0U; /* CC_OP_EFLAGS */")
        lines.append("    *cpu->pc = next_pc;")
        lines.append("    return LEMU_NATIVE_HANDLED;")

        if uses_mem:
            lines.append("mem_abort:")
            if loop_cond:
                lines.append("    if (_iter == 0) return LEMU_NATIVE_FALLBACK;")
                lines.append("    memcpy(cpu->gprs, _snap_g, sizeof(_snap_g));")
                if uses_vec:
                    lines.append(f"    for (uint32_t vi = 0; vi < {n_vregs}; vi++) memcpy(lemu_vreg_ptr(cpu, vi), _snap_v[vi], 16);")
                if uses_eflags:
                    lines.append("    *cpu->cc_src = _snap_ef;")
                    lines.append("    *cpu->cc_op = 0U;")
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
    ap = argparse.ArgumentParser(description="LEMU Post-Run Hardware Native-izer v6")
    ap.add_argument("--profile", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--include-dir", default="include")
    ap.add_argument("--cc", default=os.environ.get("CC", "gcc"))
    ap.add_argument("--portable", action="store_true")
    ap.add_argument("--keep-c", default="")
    ap.add_argument("--min-insns", type=int, default=6,
                    help="Min lifted stmts for plain straight-line blocks (loops/SIMD/crypto/REP always kept)")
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
            pc_int = int(rec.get("pc", "0"), 16) if isinstance(rec.get("pc"), str) else int(rec.get("pc", 0))

            res = None
            if ga == LEMU_ARCH_AARCH64:
                res = lift_aarch64_block(raw, pc_int)
            elif ga == LEMU_ARCH_X86_64:
                res = lift_x86_64_block(raw, pc_int)
            elif ga == LEMU_ARCH_RISCV64:
                res = lift_riscv64_block(raw, pc_int)

            if res is not None:
                res["hash_lo"] = rec["hash_lo"]
                res["hash_hi"] = rec["hash_hi"]
                res["guest_size"] = int(rec["guest_size"])
                res["flags"] = int(rec.get("flags", 0))
                res["pc_int"] = pc_int
                lifted.append(res)

    if not lifted:
        print(f"[lemu-nativeize] scanned {total} blocks, 0 eligible", file=sys.stderr)
        return 0

    inlined = build_superblocks(lifted)

    # Profitability Cost Model: keep loops, hardware offloads (SIMD/AES/CRC32/REP),
    # and large superblocks (>= min_insns). Tiny straight-line TBs stay in Tier-1 AOT
    # so QEMU's 1-cycle goto_tb direct chaining is preserved without dispatch overhead.
    hw_markers = ("lemu_v128_", "lemu_aes_", "lemu_arm64_aese", "lemu_crc32c_", "memmove(", "memset(")
    profitable = []
    pruned = 0
    for e in lifted:
        is_hw = any(any(m in st for m in hw_markers) for st in e["stmts"])
        if e["loop_cond"] or is_hw or len(e["stmts"]) >= args.min_insns:
            profitable.append(e)
        else:
            pruned += 1
    lifted = profitable

    if not lifted:
        print(f"[lemu-nativeize] scanned {total} blocks, 0 profitable (pruned {pruned} tiny TBs to preserve TCG chaining)",
              file=sys.stderr)
        return 0

    tune_flag = ""
    if not args.portable:
        tune_flag = "-march=native" if host_arch == LEMU_ARCH_X86_64 else "-mcpu=native"

    build_info = f"{host_name}-O3{'-native' if tune_flag else '-portable'}-abi5"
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
    print(f"[lemu-nativeize] ready: {args.out} ({so_kb:.1f} KB, {len(lifted)} blocks, "
          f"{loops} coalesced loops, {inlined} superblock inlines, {pruned} tiny TBs kept on TCG)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
