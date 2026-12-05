# LEMU Multi-Arch High-Performance Cross-Arch qemu-system Image
# Supports building natively on both linux/amd64 and linux/arm64 via:
#   docker buildx build --platform linux/amd64,linux/arm64 -f docker/Dockerfile -t lemu:latest .

FROM debian:trixie-slim AS builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    python3 \
    python3-venv \
    meson \
    ninja-build \
    pkg-config \
    libglib2.0-dev \
    libpixman-1-dev \
    libslirp-dev \
    libfdt-dev \
    zlib1g-dev \
    flex \
    bison \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src/lemu
COPY . .

# Run LEMU AOT standalone unit test during Docker build
RUN gcc -O2 -Wall -Wextra -Werror -DLEMU_AOT_STANDALONE_TEST -DTARGET_AARCH64 \
    -Iinclude accel/tcg/lemu-aot.c tests/unit/test-lemu-aot.c \
    -lpthread -ldl -o /tmp/test-lemu-aot \
    && /tmp/test-lemu-aot \
    && rm -f /tmp/test-lemu-aot \
    && gcc -O2 -Wall -Wextra -Werror -DLEMU_AOT_STANDALONE_TEST -DTARGET_AARCH64 \
       -Iinclude accel/tcg/lemu-aot.c accel/tcg/lemu-native.c tests/unit/test-lemu-stress.c \
       -lpthread -ldl -o /tmp/test-lemu-stress \
    && /tmp/test-lemu-stress \
    && rm -f /tmp/test-lemu-stress

# Build lean, LTO-optimized cross-arch qemu-system binaries (x86_64 + aarch64)
RUN mkdir -p build && cd build && \
    ../configure \
      --prefix=/opt/lemu \
      --target-list=x86_64-softmmu,aarch64-softmmu,riscv64-softmmu \
      --enable-tcg \
      --enable-slirp \
      --disable-gtk \
      --disable-sdl \
      --disable-vnc \
      --disable-spice \
      --disable-curses \
      --disable-docs \
      --disable-guest-agent \
      --disable-xen \
      --disable-brlapi \
      --disable-smartcard \
      --disable-libusb \
      --disable-usb-redir \
      --disable-werror \
      --extra-cflags="-O3 -fno-semantic-interposition" \
    && ninja -j"$(nproc)" \
    && ninja install

# Runtime stage: minimal footprint with QMP snapshot controller + ext4 builder
FROM debian:trixie-slim AS runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libpixman-1-0 \
    libslirp0 \
    libfdt1 \
    zlib1g \
    python3 \
    e2fsprogs \
    gcc \
    libc6-dev \
    zstd \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /var/cache/lemu /images

COPY --from=builder /opt/lemu /opt/lemu
COPY docker/lemu /usr/local/bin/lemu
COPY docker/lemu-watch.py /usr/local/bin/lemu-watch
COPY docker/lemu-precompile.sh /usr/local/bin/lemu-precompile
COPY docker/lemu-run.sh /usr/local/bin/lemu-run
COPY docker/lemu-ctl.py /usr/local/bin/lemu-ctl
COPY docker/lemu-oci2vm.sh /usr/local/bin/lemu-oci2vm
COPY docker/lemu-nativeize.py /usr/local/bin/lemu-nativeize
COPY docker/lemu-bench.sh /usr/local/bin/lemu-bench /usr/local/bin/lemu-smoke
COPY docker/lemu-smoke.sh /usr/local/bin/lemu-smoke
COPY docker/lemu-build-kernel.sh /usr/local/bin/lemu-build-kernel
COPY docker/kernel-microvm.fragment /usr/local/bin/kernel-microvm.fragment
COPY include/exec/lemu-native.h /opt/lemu/include/exec/lemu-native.h
COPY include/exec/lemu-native-ops.h /opt/lemu/include/exec/lemu-native-ops.h

RUN chmod +x /usr/local/bin/lemu /usr/local/bin/lemu-watch /usr/local/bin/lemu-precompile /usr/local/bin/lemu-run \
             /usr/local/bin/lemu-ctl /usr/local/bin/lemu-oci2vm /usr/local/bin/lemu-nativeize /usr/local/bin/lemu-bench /usr/local/bin/lemu-build-kernel

ENV PATH="/opt/lemu/bin:${PATH}"
ENV LEMU_AOT_DIR="/var/cache/lemu"
ENV LEMU_AOT_MODE="load"
ENV LEMU_AOT_STATS="1"

ENTRYPOINT ["/usr/local/bin/lemu-run"]
