#!/usr/bin/env bash
# LEMU Minimal MicroVM Kernel Builder (x86_64 bzImage & aarch64 Image)
# Builds a ~4MB fast-boot kernel with virtio-mmio/blk/net/9p and ext4.

set -euo pipefail

ARCH=""
LINUX_SRC=""
OUT_DIR="./images"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
FRAGMENT="${SCRIPT_DIR}/kernel-microvm.fragment"

usage() {
  echo "Usage: lemu-build-kernel --arch <x86_64|aarch64> --src <linux-src-dir> [--out <dir>]"
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch) ARCH="$2"; shift 2 ;;
    --src)  LINUX_SRC="$2"; shift 2 ;;
    --out)  OUT_DIR="$2"; shift 2 ;;
    *)      usage ;;
  esac
done

[[ -n "$ARCH" && -d "$LINUX_SRC" ]] || usage
mkdir -p "$OUT_DIR"

HOST_ARCH="$(uname -m)"
CROSS_COMPILE=""

if [[ "$ARCH" == "x86_64" ]]; then
  KARCH="x86_64"
  TARGET_IMG="arch/x86/boot/bzImage"
  OUT_NAME="bzImage-lemu-x86_64"
  [[ "$HOST_ARCH" != "x86_64" ]] && CROSS_COMPILE="x86_64-linux-gnu-"
elif [[ "$ARCH" == "aarch64" ]]; then
  KARCH="arm64"
  TARGET_IMG="arch/arm64/boot/Image"
  OUT_NAME="Image-lemu-aarch64"
  [[ "$HOST_ARCH" != "aarch64" && "$HOST_ARCH" != "arm64" ]] && CROSS_COMPILE="aarch64-linux-gnu-"
else
  echo "Unsupported arch: $ARCH" >&2
  exit 1
fi

BUILD_DIR="${LINUX_SRC}/build-lemu-${ARCH}"
mkdir -p "$BUILD_DIR"

echo "[lemu-build-kernel] configuring ${ARCH} microvm kernel..."
make -C "$LINUX_SRC" O="$BUILD_DIR" ARCH="$KARCH" CROSS_COMPILE="$CROSS_COMPILE" defconfig
KCONFIG_CONFIG="${BUILD_DIR}/.config" "${LINUX_SRC}/scripts/kconfig/merge_config.sh" \
  -m -O "$BUILD_DIR" "${BUILD_DIR}/.config" "$FRAGMENT"
make -C "$LINUX_SRC" O="$BUILD_DIR" ARCH="$KARCH" CROSS_COMPILE="$CROSS_COMPILE" olddefconfig

echo "[lemu-build-kernel] compiling with $(nproc) jobs..."
make -C "$LINUX_SRC" O="$BUILD_DIR" ARCH="$KARCH" CROSS_COMPILE="$CROSS_COMPILE" -j"$(nproc)" \
  $([[ "$ARCH" == "x86_64" ]] && echo "bzImage" || echo "Image")

cp "${BUILD_DIR}/${TARGET_IMG}" "${OUT_DIR}/${OUT_NAME}"
echo "[lemu-build-kernel] built ${OUT_DIR}/${OUT_NAME} ($(du -h "${OUT_DIR}/${OUT_NAME}" | cut -f1))"
