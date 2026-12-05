#!/usr/bin/env bash
# LEMU AOT Precompiler + Optional CoW Snapshot Builder for Cross-Arch qemu-system

set -euo pipefail

GUEST_ARCH=""
KERNEL=""
INITRD=""
ROOTFS=""
AOT_FILE=""
SNAPSHOT=""
CPUS="$(nproc)"
MEM="1024M"
APPEND_EXTRA=""
BENCH="0"
NATIVEIZE="0"

usage() {
  cat <<EOF
Usage: lemu-precompile --arch <x86_64|aarch64> --kernel <path> [options]
  --arch <x86_64|aarch64>   Target guest architecture
  --kernel <path>           Linux kernel image (bzImage / Image)
  --initrd <path>           Optional initramfs image
  --rootfs <path>           Optional raw/ext4 rootfs disk image
  --aot-file <path>         Output .lemu-aot cache path (default: /var/cache/lemu/<arch>.lemu-aot)
  --snapshot <path>         Capture mapped-ram VM snapshot (.vmstate) once guest emits LEMU_READY
  --cpus <N>                vCPU count for MTTCG (default: host nproc)
  --mem <size>              Guest RAM size (default: 1024M)
  --append <cmdline>        Extra kernel cmdline (e.g. "init=/sbin/lemu-init")
  --bench                   Run a second pass in load mode to compare cold vs AOT warm time
  --nativeize               Compile hot blocks into hardware-native .so after recording
EOF
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch)     GUEST_ARCH="$2"; shift 2 ;;
    --kernel)   KERNEL="$2"; shift 2 ;;
    --initrd)   INITRD="$2"; shift 2 ;;
    --rootfs)   ROOTFS="$2"; shift 2 ;;
    --aot-file) AOT_FILE="$2"; shift 2 ;;
    --snapshot) SNAPSHOT="$2"; shift 2 ;;
    --cpus)     CPUS="$2"; shift 2 ;;
    --mem)      MEM="$2"; shift 2 ;;
    --append)   APPEND_EXTRA="$2"; shift 2 ;;
    --bench)     BENCH="1"; shift ;;
    --nativeize) NATIVEIZE="1"; shift ;;
    *)          usage ;;
  esac
done

[[ -n "$GUEST_ARCH" && -n "$KERNEL" ]] || usage
AOT_FILE="${AOT_FILE:-${LEMU_AOT_DIR:-/var/cache/lemu}/${GUEST_ARCH}.lemu-aot}"
mkdir -p "$(dirname "$AOT_FILE")"

# If --snapshot is requested, delegate to lemu-ctl (QMP stop + lemu-aot-flush + mapped-ram migrate)
if [[ -n "$SNAPSHOT" ]]; then
  CTL_BIN="$(command -v lemu-ctl || echo "$(dirname "$0")/lemu-ctl.py")"
  CTL_ARGS=(
    capture
    --arch "$GUEST_ARCH"
    --kernel "$KERNEL"
    --aot-file "$AOT_FILE"
    --snapshot "$SNAPSHOT"
    --cpus "$CPUS"
    --mem "$MEM"
    --append "$APPEND_EXTRA"
  )
  [[ -n "$INITRD" ]] && CTL_ARGS+=(--initrd "$INITRD")
  [[ -n "$ROOTFS" ]] && CTL_ARGS+=(--rootfs "$ROOTFS")
  exec "$CTL_BIN" "${CTL_ARGS[@]}"
fi

build_qemu_cmd() {
  local -n out_arr=$1
  if [[ "$GUEST_ARCH" == "x86_64" ]]; then
    out_arr=(
      qemu-system-x86_64
      -M microvm,x-option-roms=off,pit=off,pic=off,rtc=on
      -cpu max
      -accel "tcg,thread=multi,tb-size=512"
      -smp "$CPUS"
      -m "$MEM"
      -kernel "$KERNEL"
      -append "console=ttyS0 reboot=t panic=-1 ${APPEND_EXTRA}"
      -nographic -no-reboot
    )
  elif [[ "$GUEST_ARCH" == "aarch64" ]]; then
    out_arr=(
      qemu-system-aarch64
      -M virt,gic-version=3
      -cpu max
      -accel "tcg,thread=multi,tb-size=512"
      -smp "$CPUS"
      -m "$MEM"
      -kernel "$KERNEL"
      -append "console=ttyAMA0 panic=-1 ${APPEND_EXTRA}"
      -nographic -no-reboot
    )
  else
    echo "Unsupported guest arch: $GUEST_ARCH" >&2
    exit 1
  fi

  [[ -n "$INITRD" ]] && out_arr+=(-initrd "$INITRD")
  if [[ -n "$ROOTFS" ]]; then
    if [[ "$GUEST_ARCH" == "x86_64" ]]; then
      out_arr+=(-drive "id=root,file=${ROOTFS},format=raw,if=none" -device "virtio-blk-device,drive=root")
    else
      out_arr+=(-drive "id=root,file=${ROOTFS},format=raw,if=none" -device "virtio-blk-pci,drive=root")
    fi
  fi
}

QEMU_CMD=()
build_qemu_cmd QEMU_CMD

echo "[lemu-precompile] Pass 1 (RECORD) -> ${AOT_FILE}"
T0=$(date +%s%3N)
PROF_FILE="${AOT_FILE%.lemu-aot}.prof"
NATIVE_SO="$(dirname "$AOT_FILE")/lemu-native-${GUEST_ARCH}.so"
if [[ "$NATIVEIZE" == "1" ]]; then
  LEMU_NATIVE_PROFILE="$PROF_FILE" LEMU_AOT_FILE="$AOT_FILE" LEMU_AOT_MODE="record" LEMU_AOT_STATS="1" "${QEMU_CMD[@]}"
  NAT_BIN="$(command -v lemu-nativeize || echo "$(dirname "$0")/lemu-nativeize.py")"
  INC_DIR="/opt/lemu/include"; [[ -d "$INC_DIR" ]] || INC_DIR="include"
  "$NAT_BIN" --profile "$PROF_FILE" --out "$NATIVE_SO" --include-dir "$INC_DIR"
else
  LEMU_AOT_FILE="$AOT_FILE" LEMU_AOT_MODE="record" LEMU_AOT_STATS="1" "${QEMU_CMD[@]}"
fi
T1=$(date +%s%3N)
echo "[lemu-precompile] Record pass finished in $((T1 - T0)) ms"

if [[ "$BENCH" == "1" ]]; then
  echo "[lemu-precompile] Pass 2 (AOT LOAD) <- ${AOT_FILE}"
  T2=$(date +%s%3N)
  LEMU_AOT_FILE="$AOT_FILE" LEMU_AOT_MODE="load" LEMU_AOT_STATS="1" "${QEMU_CMD[@]}"
  T3=$(date +%s%3N)
  echo "[lemu-precompile] AOT warm pass finished in $((T3 - T2)) ms (cold record: $((T1 - T0)) ms)"
fi
