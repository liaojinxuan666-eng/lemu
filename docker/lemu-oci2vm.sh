#!/usr/bin/env bash
# LEMU OCI-to-MicroVM Rootfs Converter (lemu-oci2vm.sh)
# Converts any cross-arch Docker/OCI image (linux/amd64 or linux/arm64) into a
# bootable ext4 rootfs image with an injected /sbin/lemu-init hook for automatic
# AOT warm-up + snapshot capture. Requires NO root privileges or loop mounts.

set -euo pipefail

IMAGE=""
ARCH=""
OUT_ROOTFS=""
SIZE_MB="512"
WARMUP_CMD=""
SHELL_BIN="/bin/sh"

usage() {
  cat <<EOF
Usage: lemu-oci2vm --image <oci-image> --arch <x86_64|aarch64> --out <rootfs.ext4> [options]
  --image <ref>        Docker/OCI image (e.g. alpine:latest, debian:12-slim, python:3.12-slim)
  --arch <arch>        Target architecture: x86_64 or aarch64
  --out <path>         Output ext4 rootfs image path
  --size-mb <N>        Rootfs image size in MiB (default: 512)
  --warmup-cmd <cmd>   Command to run during boot before emitting LEMU_READY (warms AOT cache)
  --shell <path>       Interactive shell/entrypoint after LEMU_READY (default: /bin/sh)
EOF
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image)      IMAGE="$2"; shift 2 ;;
    --arch)       ARCH="$2"; shift 2 ;;
    --out)        OUT_ROOTFS="$2"; shift 2 ;;
    --size-mb)    SIZE_MB="$2"; shift 2 ;;
    --warmup-cmd) WARMUP_CMD="$2"; shift 2 ;;
    --shell)      SHELL_BIN="$2"; shift 2 ;;
    *)            usage ;;
  esac
done

[[ -n "$IMAGE" && -n "$ARCH" && -n "$OUT_ROOTFS" ]] || usage

if [[ "$ARCH" == "x86_64" ]]; then
  OCI_PLATFORM="linux/amd64"
elif [[ "$ARCH" == "aarch64" ]]; then
  OCI_PLATFORM="linux/arm64"
else
  echo "[lemu-oci2vm] Unsupported arch: $ARCH" >&2
  exit 1
fi

command -v docker >/dev/null || { echo "[lemu-oci2vm] docker CLI is required" >&2; exit 1; }
command -v mke2fs >/dev/null || { echo "[lemu-oci2vm] mke2fs (e2fsprogs) is required" >&2; exit 1; }

TMPDIR="$(mktemp -d -t lemu-oci2vm-XXXXXX)"
CID=""
cleanup() {
  [[ -n "$CID" ]] && docker rm -f "$CID" >/dev/null 2>&1 || true
  rm -rf "$TMPDIR"
}
trap cleanup EXIT

ROOTDIR="${TMPDIR}/rootfs"
mkdir -p "$ROOTDIR"

echo "[lemu-oci2vm] pulling/creating container for ${IMAGE} (${OCI_PLATFORM})..."
CID="$(docker create --platform "$OCI_PLATFORM" "$IMAGE" /bin/true)"

echo "[lemu-oci2vm] exporting OCI filesystem..."
docker export "$CID" | tar -C "$ROOTDIR" -xf -

mkdir -p "${ROOTDIR}/proc" "${ROOTDIR}/sys" "${ROOTDIR}/dev" "${ROOTDIR}/dev/pts" \
         "${ROOTDIR}/tmp" "${ROOTDIR}/run" "${ROOTDIR}/sbin"

# Inject minimal /sbin/lemu-init that mounts pseudo-fs, warms up AOT cache,
# signals LEMU_READY for snapshot capture, and starts an interactive shell.
cat > "${ROOTDIR}/sbin/lemu-init" <<EOF
#!/bin/sh
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
mount -t proc proc /proc 2>/dev/null || true
mount -t sysfs sysfs /sys 2>/dev/null || true
mount -t devtmpfs devtmpfs /dev 2>/dev/null || true
mkdir -p /dev/pts /tmp /run
mount -t devpts devpts /dev/pts 2>/dev/null || true
mount -t tmpfs tmpfs /tmp 2>/dev/null || true
mount -t tmpfs tmpfs /run 2>/dev/null || true
hostname lemu-vm 2>/dev/null || true
mkdir -p /workspace
mount -t 9p -o trans=virtio,version=9p2000.L,cache=loose lemu_host /workspace 2>/dev/null || true

# Optional AOT warm-up workload (records hot interpreter/library TBs)
if [ -n "${WARMUP_CMD}" ]; then
    /bin/sh -c "${WARMUP_CMD}" || true
fi

# Signal host lemu-ctl.py that boot + warm-up are complete for snapshot capture
echo "LEMU_READY"

# Hand off to interactive shell (survives snapshot restore seamlessly)
if [ -x "${SHELL_BIN}" ]; then
    exec "${SHELL_BIN}" -l
else
    exec /bin/sh
fi
EOF
chmod +x "${ROOTDIR}/sbin/lemu-init"

echo "[lemu-oci2vm] building ${SIZE_MB} MiB ext4 image -> ${OUT_ROOTFS}..."
mkdir -p "$(dirname "$(realpath -m "$OUT_ROOTFS")")"
truncate -s "${SIZE_MB}M" "$OUT_ROOTFS"
mke2fs -q -t ext4 -d "$ROOTDIR" -L lemu-root -F "$OUT_ROOTFS"

echo "[lemu-oci2vm] done! Boot with kernel cmdline: init=/sbin/lemu-init"
