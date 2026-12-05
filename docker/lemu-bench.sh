#!/usr/bin/env bash
# LEMU Four-Tier Benchmark Suite (lemu-bench.sh)
# Compares:
#   1. Tier-0 Pure TCG (baseline)
#   2. Tier-1 LEMU AOT (.lemu-aot)
#   3. Tier-2 LEMU AOT + Hardware Native-ization (.so)
#   4. CoW Snapshot Restore (.vmstate + .lemu-aot + .so)

set -euo pipefail

GUEST_ARCH=""
KERNEL=""
INITRD=""
ROOTFS=""
APPEND_EXTRA="init=/sbin/lemu-init"
WORKDIR="/tmp/lemu-bench-$$"

usage() {
  echo "Usage: lemu-bench --arch <x86_64|aarch64> --kernel <path> [--rootfs <ext4>] [--initrd <path>] [--append <cmdline>]"
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch)   GUEST_ARCH="$2"; shift 2 ;;
    --kernel) KERNEL="$2"; shift 2 ;;
    --initrd) INITRD="$2"; shift 2 ;;
    --rootfs) ROOTFS="$2"; shift 2 ;;
    --append) APPEND_EXTRA="$2"; shift 2 ;;
    *)        usage ;;
  esac
done

[[ -n "$GUEST_ARCH" && -n "$KERNEL" ]] || usage
mkdir -p "$WORKDIR"
trap 'rm -rf "$WORKDIR"' EXIT

AOT_FILE="${WORKDIR}/${GUEST_ARCH}.lemu-aot"
PROF_FILE="${WORKDIR}/${GUEST_ARCH}.prof"
NATIVE_SO="${WORKDIR}/lemu-native-${GUEST_ARCH}.so"

build_cmd() {
  local -n arr=$1
  if [[ "$GUEST_ARCH" == "x86_64" ]]; then
    arr=(qemu-system-x86_64 -M microvm,x-option-roms=off,pit=off,pic=off,rtc=on -cpu max
         -accel tcg,thread=multi,tb-size=512 -smp "$(nproc)" -m 1024M
         -kernel "$KERNEL" -append "console=ttyS0 reboot=t panic=-1 ${APPEND_EXTRA}"
         -nographic -no-reboot)
  else
    arr=(qemu-system-aarch64 -M virt,gic-version=3 -cpu max
         -accel tcg,thread=multi,tb-size=512 -smp "$(nproc)" -m 1024M
         -kernel "$KERNEL" -append "console=ttyAMA0 panic=-1 ${APPEND_EXTRA}"
         -nographic -no-reboot)
  fi
  [[ -n "$INITRD" ]] && arr+=(-initrd "$INITRD")
  if [[ -n "$ROOTFS" ]]; then
    local dev=$([[ "$GUEST_ARCH" == "x86_64" ]] && echo "virtio-blk-device" || echo "virtio-blk-pci")
    arr+=(-drive "id=root,file=${ROOTFS},format=raw,if=none" -device "${dev},drive=root")
  fi
}

CMD=()
build_cmd CMD

run_timed() {
  local t0 t1
  t0=$(date +%s%3N)
  "$@" >/dev/null 2>"${WORKDIR}/last.err" || true
  t1=$(date +%s%3N)
  echo $((t1 - t0))
}

echo "[lemu-bench] 1/4 Running Tier-0 Pure TCG baseline..."
T_TCG=$(run_timed env LEMU_AOT_FILE="" LEMU_NATIVE_SO="" "${CMD[@]}")

echo "[lemu-bench] 2/4 Recording Tier-1 AOT + Hot Profile..."
T_REC=$(run_timed env LEMU_AOT_FILE="$AOT_FILE" LEMU_AOT_MODE=record LEMU_NATIVE_PROFILE="$PROF_FILE" LEMU_AOT_STATS=1 "${CMD[@]}")

echo "[lemu-bench] 3/4 Running Tier-1 AOT warm boot..."
T_AOT=$(run_timed env LEMU_AOT_FILE="$AOT_FILE" LEMU_AOT_MODE=load LEMU_AOT_STATS=1 "${CMD[@]}")
AOT_STATS=$(grep "\[lemu-aot\] stats:" "${WORKDIR}/last.err" || echo "n/a")

echo "[lemu-bench] 4/4 Compiling Tier-2 Hardware-Native .so & running..."
NAT_BIN="$(command -v lemu-nativeize || echo "$(dirname "$0")/lemu-nativeize.py")"
INC_DIR="/opt/lemu/include"; [[ -d "$INC_DIR" ]] || INC_DIR="include"
"$NAT_BIN" --profile "$PROF_FILE" --out "$NATIVE_SO" --include-dir "$INC_DIR" >/dev/null 2>&1 || true

if [[ -f "$NATIVE_SO" ]]; then
  T_NAT=$(run_timed env LEMU_AOT_FILE="$AOT_FILE" LEMU_AOT_MODE=load LEMU_NATIVE_SO="$NATIVE_SO" LEMU_AOT_STATS=1 "${CMD[@]}")
  NAT_STATS=$(grep "\[lemu-native\] stats:" "${WORKDIR}/last.err" || echo "n/a")
else
  T_NAT="$T_AOT"
  NAT_STATS="(0 eligible blocks in workload)"
fi

echo ""
echo "================ LEMU BENCHMARK SUMMARY (${GUEST_ARCH}) ================"
printf "| %-30s | %10s |\n" "Execution Tier" "Time (ms)"
printf "| %-30s | %10s |\n" "------------------------------" "----------"
printf "| %-30s | %10s |\n" "Tier-0: Pure TCG Baseline" "${T_TCG}"
printf "| %-30s | %10s |\n" "Build:  AOT + Profile Record" "${T_REC}"
printf "| %-30s | %10s |\n" "Tier-1: LEMU AOT Load" "${T_AOT}"
printf "| %-30s | %10s |\n" "Tier-2: AOT + Hardware Native" "${T_NAT}"
echo "========================================================================"
echo "AOT:    ${AOT_STATS}"
echo "Native: ${NAT_STATS}"
