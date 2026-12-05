#!/usr/bin/env bash
# LEMU Production Container Entrypoint for Cross-Arch qemu-system
# Auto-detects .lemu-aot cache AND optional .vmstate CoW snapshot for instant boot.

set -euo pipefail

GUEST_ARCH="${LEMU_GUEST_ARCH:-}"
if [[ -z "$GUEST_ARCH" ]]; then
  HOST_ARCH="$(uname -m)"
  if [[ "$HOST_ARCH" == "aarch64" || "$HOST_ARCH" == "arm64" ]]; then
    GUEST_ARCH="x86_64"
  else
    GUEST_ARCH="aarch64"
  fi
fi

export LEMU_AOT_FILE="${LEMU_AOT_FILE:-${LEMU_AOT_DIR:-/var/cache/lemu}/${GUEST_ARCH}.lemu-aot}"
export LEMU_AOT_MODE="${LEMU_AOT_MODE:-load}"
export LEMU_AOT_STATS="${LEMU_AOT_STATS:-1}"
DEFAULT_NATIVE_SO="${LEMU_AOT_DIR:-/var/cache/lemu}/lemu-native-${GUEST_ARCH}.so"
if [[ -z "${LEMU_NATIVE_SO:-}" && -f "$DEFAULT_NATIVE_SO" ]]; then
  export LEMU_NATIVE_SO="$DEFAULT_NATIVE_SO"
fi

CPUS="${LEMU_CPUS:-$(nproc)}"
MEM="${LEMU_MEM:-1024M}"
TB_SIZE="${LEMU_TB_SIZE:-512}"
SNAPSHOT="${LEMU_SNAPSHOT:-${LEMU_AOT_DIR:-/var/cache/lemu}/${GUEST_ARCH}.vmstate}"
SHARE_ARGS=()
if [[ -n "${LEMU_SHARE_DIR:-}" && -d "${LEMU_SHARE_DIR}" ]]; then
  SHARE_ARGS=(-virtfs "local,path=${LEMU_SHARE_DIR},mount_tag=lemu_host,security_model=none")
fi

# Fast-path: if a matching CoW snapshot + kernel/rootfs are configured, instant-restore!
if [[ -f "$SNAPSHOT" && -n "${LEMU_KERNEL:-}" && "${LEMU_NO_SNAPSHOT:-0}" != "1" ]]; then
  CTL_BIN="$(command -v lemu-ctl || echo "$(dirname "$0")/lemu-ctl.py")"
  CTL_ARGS=(
    restore
    --arch "$GUEST_ARCH"
    --kernel "$LEMU_KERNEL"
    --aot-file "$LEMU_AOT_FILE"
    --snapshot "$SNAPSHOT"
    --cpus "$CPUS"
    --mem "$MEM"
    --tb-size "$TB_SIZE"
    --aot-mode "$LEMU_AOT_MODE"
  )
  [[ -n "${LEMU_INITRD:-}" ]] && CTL_ARGS+=(--initrd "$LEMU_INITRD")
  [[ -n "${LEMU_ROOTFS:-}" ]] && CTL_ARGS+=(--rootfs "$LEMU_ROOTFS")
  [[ -n "${LEMU_APPEND:-}" ]] && CTL_ARGS+=(--append "$LEMU_APPEND")
  exec "$CTL_BIN" "${CTL_ARGS[@]}"
fi

if [[ "$GUEST_ARCH" == "x86_64" ]]; then
  exec qemu-system-x86_64 \
    -M microvm,x-option-roms=off,pit=off,pic=off,rtc=on \
    -cpu max \
    -accel "tcg,thread=multi,tb-size=${TB_SIZE}" \
    -smp "$CPUS" \
    -m "$MEM" \
    -nographic \
    "${SHARE_ARGS[@]}" \
    "$@"
elif [[ "$GUEST_ARCH" == "aarch64" ]]; then
  exec qemu-system-aarch64 \
    -M virt,gic-version=3 \
    -cpu max \
    -accel "tcg,thread=multi,tb-size=${TB_SIZE}" \
    -smp "$CPUS" \
    -m "$MEM" \
    -nographic \
    "${SHARE_ARGS[@]}" \
    "$@"
elif [[ "$GUEST_ARCH" == "riscv64" ]]; then
  exec qemu-system-riscv64 \
    -M virt \
    -cpu max \
    -accel "tcg,thread=multi,tb-size=${TB_SIZE}" \
    -smp "$CPUS" \
    -m "$MEM" \
    -nographic \
    "${SHARE_ARGS[@]}" \
    "$@"
else
  echo "[lemu-run] Unsupported LEMU_GUEST_ARCH=${GUEST_ARCH}" >&2
  exit 1
fi
