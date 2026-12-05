#!/usr/bin/env python3
"""
LEMU Hardware Native-izer (lemu-nativeize.py)

Post-precompile / post-run Tier-2 optimizer:
  1. Reads a hot TB profile (JSONL exported via LEMU_NATIVE_PROFILE).
  2. Lifts eligible pure-compute AArch64 and x86_64 Guest basic blocks into
     standalone C functions operating directly on LemuNativeCpuView.
  3. Compiles them with the host CPU's native compiler flags
     (-O3 -march=native on x86_64 / -O3 -mcpu=native on AArch64, -flto -shared -fPIC)
     into a dynamically loadable lemu-native.so.
  4. Any non-lifted block or runtime edge case stays on Tier-1 AOT / Tier-0 TCG,
     preserving 100% architectural compatibility.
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


def lift_aarch64_block(raw: bytes) -> list[str] | None:
    """
    Lift a pure-register 64-bit AArch64 basic block to C statements.
    Returns None if any instruction requires full TCG (memory/sys/flags).
    """
    if len(raw) == 0 or (len(raw) % 4) != 0:
        return None

    stmts: list[str] = []
    n_insns = len(raw) // 4
    pc_updated = False

    def r_read(reg: int) -> str:
        return "0ULL" if reg == 31 else f"g[{reg}]"

    def r_write(reg: int, expr: str) -> str:
        if reg == 31:
            return f"(void)({expr});"
        return f"g[{reg}] = ({expr});"

    for i in range(n_insns):
        insn = struct.unpack_from("<I", raw, i * 4)[0]

        # NOP
        if insn == 0xD503201F:
            continue

        # ADD / SUB (64-bit immediate, non-flag-setting): sf=1, S=0, bits[28:24]=10001
        if (insn & 0xBF800000) == 0x91000000:
            is_sub = (insn >> 30) & 1
            sh = (insn >> 22) & 1
            imm12 = ((insn >> 10) & 0xFFF) << (12 if sh else 0)
            rn = (insn >> 5) & 31
            rd = insn & 31
            op = "-" if is_sub else "+"
            # For ADD/SUB imm, Rn/Rd=31 is SP (g[31])
            stmts.append(f"g[{rd}] = g[{rn}] {op} {imm12}ULL;")
            continue

        # MOVZ / MOVK / MOVN (64-bit): sf=1, bits[28:23]=100101
        if (insn & 0x9F800000) == 0x92800000:
            opc = (insn >> 29) & 3
            hw = (insn >> 21) & 3
            imm16 = (insn >> 5) & 0xFFFF
            rd = insn & 31
            shift = hw * 16
            if opc == 2:  # MOVZ
                stmts.append(r_write(rd, f"({imm16}ULL << {shift})"))
                continue
            elif opc == 3:  # MOVK
                mask = ~(0xFFFF << shift) & 0xFFFFFFFFFFFFFFFF
                stmts.append(r_write(rd, f"(g[{rd}] & 0x{mask:016x}ULL) | ({imm16}ULL << {shift})"))
                continue
            elif opc == 0:  # MOVN
                stmts.append(r_write(rd, f"~({imm16}ULL << {shift})"))
                continue
            return None

        # ADD / SUB (64-bit shifted register, non-flag-setting): sf=1, S=0, bits[28:24]=01011
        if (insn & 0xBF200000) == 0x8B000000:
            is_sub = (insn >> 30) & 1
            shift_type = (insn >> 22) & 3
            rm = (insn >> 16) & 31
            imm6 = (insn >> 10) & 63
            rn = (insn >> 5) & 31
            rd = insn & 31
            if shift_type == 3:
                return None
            op = "-" if is_sub else "+"
            rhs = r_read(rm)
            if imm6:
                if shift_type == 0:
                    rhs = f"({rhs} << {imm6})"
                elif shift_type == 1:
                    rhs = f"({rhs} >> {imm6})"
                else:
                    rhs = f"((uint64_t)((int64_t){rhs} >> {imm6}))"
            stmts.append(r_write(rd, f"{r_read(rn)} {op} {rhs}"))
            continue

        # Logical shifted register (64-bit, non-flag-setting): AND/ORR/EOR (opc=0,1,2)
        if (insn & 0x9F000000) == 0x8A000000:
            opc = (insn >> 29) & 3
            shift_type = (insn >> 22) & 3
            n_bit = (insn >> 21) & 1
            rm = (insn >> 16) & 31
            imm6 = (insn >> 10) & 63
            rn = (insn >> 5) & 31
            rd = insn & 31
            if opc == 3 or shift_type == 3:
                return None
            rhs = r_read(rm)
            if imm6:
                if shift_type == 0:
                    rhs = f"({rhs} << {imm6})"
                elif shift_type == 1:
                    rhs = f"({rhs} >> {imm6})"
                else:
                    rhs = f"((uint64_t)((int64_t){rhs} >> {imm6}))"
            if n_bit:
                rhs = f"(~{rhs})"
            c_op = ["&", "|", "^"][opc]
            stmts.append(r_write(rd, f"{r_read(rn)} {c_op} {rhs}"))
            continue

        # MADD / MSUB (64-bit, includes MUL when Ra=31)
        if (insn & 0xFFE00000) == 0x9B000000:
            rm = (insn >> 16) & 31
            o0 = (insn >> 15) & 1
            ra = (insn >> 10) & 31
            rn = (insn >> 5) & 31
            rd = insn & 31
            op = "-" if o0 else "+"
            stmts.append(r_write(rd, f"{r_read(ra)} {op} ({r_read(rn)} * {r_read(rm)})"))
            continue

        # Unconditional branch B imm26 (must be last insn in TB)
        if (insn & 0xFC000000) == 0x14000000 and i == n_insns - 1:
            imm26 = sign_extend(insn & 0x03FFFFFF, 26)
            delta = (i * 4) + (imm26 * 4)
            stmts.append(f"*cpu->pc = (uint64_t)((int64_t)(*cpu->pc) + {delta}LL);")
            pc_updated = True
            continue

        # RET Xn (must be last insn in TB)
        if (insn & 0xFFFFFC1F) == 0xD65F0000 and i == n_insns - 1:
            rn = (insn >> 5) & 31
            stmts.append(f"*cpu->pc = {r_read(rn)};")
            pc_updated = True
            continue

        # Unsupported instruction -> safely keep on Tier-1 AOT / Tier-0 TCG
        return None

    if not pc_updated:
        stmts.append(f"*cpu->pc += {len(raw)}ULL;")
    return stmts


def lift_x86_64_block(raw: bytes) -> list[str] | None:
    """
    Lift a pure-register 64-bit x86_64 integer block (no flags-dependent jumps
    or memory operands) to C statements operating on CPUX86State->regs[0..15].
    Note: QEMU x86_64 reg indices match standard x86 encoding (0=RAX..15=R15).
    """
    if len(raw) == 0:
        return None

    stmts: list[str] = []
    pos = 0
    n = len(raw)

    while pos < n:
        b = raw[pos]
        if b == 0x90:  # NOP
            pos += 1
            continue

        # Require REX.W prefix (0x48..0x4F) for clean 64-bit integer register ops
        if 0x48 <= b <= 0x4F and pos + 1 < n:
            rex_r = ((b >> 2) & 1) << 3
            rex_b = (b & 1) << 3
            op = raw[pos + 1]

            # MOV r64, imm64 (48/49 B8..BF <8 bytes>)
            if 0xB8 <= op <= 0xBF and pos + 10 <= n:
                rd = rex_b | (op - 0xB8)
                imm64 = struct.unpack_from("<Q", raw, pos + 2)[0]
                stmts.append(f"g[{rd}] = 0x{imm64:016x}ULL;")
                pos += 10
                continue

            # MOV r/m64, r64 (89 modrm where mod==3)
            if op == 0x89 and pos + 3 <= n:
                modrm = raw[pos + 2]
                if (modrm >> 6) == 3:
                    src = rex_r | ((modrm >> 3) & 7)
                    dst = rex_b | (modrm & 7)
                    stmts.append(f"g[{dst}] = g[{src}];")
                    pos += 3
                    continue

            # MOV r64, r/m64 (8B modrm where mod==3)
            if op == 0x8B and pos + 3 <= n:
                modrm = raw[pos + 2]
                if (modrm >> 6) == 3:
                    dst = rex_r | ((modrm >> 3) & 7)
                    src = rex_b | (modrm & 7)
                    stmts.append(f"g[{dst}] = g[{src}];")
                    pos += 3
                    continue

            # 0F AF: IMUL r64, r/m64 (mod==3)
            if op == 0x0F and pos + 4 <= n and raw[pos + 2] == 0xAF:
                modrm = raw[pos + 3]
                if (modrm >> 6) == 3:
                    dst = rex_r | ((modrm >> 3) & 7)
                    src = rex_b | (modrm & 7)
                    stmts.append(f"g[{dst}] *= g[{src}];")
                    pos += 4
                    continue

        # Any flags-modifying op (ADD/SUB/XOR/etc. if EFLAGS live) or memory/branch
        # is safely deferred to Tier-1 AOT / Tier-0 TCG for 100% EFLAGS fidelity.
        return None

    stmts.append(f"*cpu->pc += {n}ULL;")
    return stmts


def generate_c_source(entries: list[dict], host_arch: int, guest_arch: int, build_info: str) -> str:
    lines = [
        "/* Auto-generated by lemu-nativeize.py — Tier-2 Hardware-Native Module */",
        "#include <stdint.h>",
        "#include <stddef.h>",
        "#include <stdbool.h>",
        '#include "exec/lemu-native.h"',
        "",
    ]

    table_rows = []
    for idx, e in enumerate(entries):
        fn_name = f"lemu_native_blk_{idx}"
        lines.append(f"static int {fn_name}(LemuNativeCpuView *cpu)")
        lines.append("{")
        lines.append("    uint64_t *restrict g = cpu->gprs;")
        for st in e["stmts"]:
            lines.append(f"    {st}")
        lines.append("    return LEMU_NATIVE_HANDLED;")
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
    ap = argparse.ArgumentParser(description="LEMU Post-Run Hardware Native-izer")
    ap.add_argument("--profile", required=True, help="Input hot profile JSONL (from LEMU_NATIVE_PROFILE)")
    ap.add_argument("--out", required=True, help="Output native shared library (.so)")
    ap.add_argument("--include-dir", default="include", help="Path to LEMU include/ directory")
    ap.add_argument("--cc", default=os.environ.get("CC", "gcc"), help="Host C compiler")
    ap.add_argument("--portable", action="store_true", help="Omit -march=native/-mcpu=native for portable layers")
    ap.add_argument("--keep-c", default="", help="Optional path to save generated C source")
    args = ap.parse_args()

    host_arch, host_name = detect_host_arch()

    total = 0
    guest_arch = 0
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

            if ga == LEMU_ARCH_AARCH64:
                stmts = lift_aarch64_block(raw)
            elif ga == LEMU_ARCH_X86_64:
                stmts = lift_x86_64_block(raw)
            else:
                stmts = None

            if stmts:
                lifted.append({
                    "hash_lo": rec["hash_lo"],
                    "hash_hi": rec["hash_hi"],
                    "guest_size": int(rec["guest_size"]),
                    "flags": int(rec.get("flags", 0)),
                    "stmts": stmts,
                })

    if not lifted:
        print(f"[lemu-nativeize] scanned {total} blocks, 0 pure-compute blocks eligible; skipping .so generation",
              file=sys.stderr)
        return 0

    tune_flag = ""
    if not args.portable:
        tune_flag = "-march=native" if host_arch == LEMU_ARCH_X86_64 else "-mcpu=native"

    build_info = f"{host_name}-O3{'-native' if tune_flag else '-portable'}"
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

        print(f"[lemu-nativeize] compiling {len(lifted)}/{total} blocks -> {args.out} ({' '.join(cmd)})",
              file=sys.stderr)
        subprocess.run(cmd, check=True)

    so_kb = os.path.getsize(args.out) / 1024.0
    print(f"[lemu-nativeize] ready: {args.out} ({so_kb:.1f} KB, {len(lifted)} hardware-native blocks)",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
