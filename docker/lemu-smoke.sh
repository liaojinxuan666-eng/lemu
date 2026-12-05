#!/usr/bin/env bash
# LEMU Real Binary Smoke Test (lemu-smoke.sh)
# Launches actual compiled qemu-system-x86_64 and qemu-system-aarch64 binaries
# in paused (-S) mode with QMP to verify:
#   1. Zero startup abort (validates HMP hmp-commands-info.hx registration)
#   2. QMP query-lemu-aot returns expected LEMU version
#   3. QMP lemu-aot-flush succeeds cleanly

set -euo pipefail

BIN_DIR="${1:-./build}"

test_binary() {
  local bin="$1"
  local arch="$2"
  local sock="/tmp/lemu-smoke-${arch}-$$.sock"
  local aot="/tmp/lemu-smoke-${arch}-$$.lemu-aot"
  rm -f "$sock" "$aot"

  if [[ ! -x "$bin" ]]; then
    echo "[lemu-smoke] skipping missing binary: $bin"
    return 0
  fi

  local machine_args=(-M microvm)
  [[ "$arch" == "aarch64" ]] && machine_args=(-M virt)
  [[ "$arch" == "riscv64" ]] && machine_args=(-M virt)

  LEMU_AOT_FILE="$aot" LEMU_AOT_MODE=record \
    "$bin" "${machine_args[@]}" -accel tcg -S -nographic -monitor none \
    -qmp "unix:${sock},server,nowait" >/dev/null 2>&1 &
  local pid=$!

  python3 -B - "$sock" "$arch" << 'EOF'
import json, socket, sys, time

sock_path, arch = sys.argv[1], sys.argv[2]
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(5.0)
for _ in range(100):
    try:
        s.connect(sock_path)
        break
    except OSError:
        time.sleep(0.05)

def recv_msg():
    buf = b""
    while b"\n" not in buf:
        c = s.recv(4096)
        if not c:
            raise EOFError("QMP closed")
        buf += c
    return json.loads(buf.split(b"\n", 1)[0].decode())

def cmd(name):
    s.sendall((json.dumps({"execute": name}) + "\n").encode())
    while True:
        m = recv_msg()
        if "event" in m:
            continue
        if "error" in m:
            raise RuntimeError(m["error"])
        return m.get("return", {})

recv_msg()  # greeting
cmd("qmp_capabilities")
info = cmd("query-lemu-aot").get("human-readable-text", "")
assert "lemu_version: 1.4.0" in info, f"unexpected query-lemu-aot: {info}"
cmd("lemu-aot-flush")
cmd("quit")
s.close()
print(f"[PASS] lemu-smoke ({arch}): startup + QMP query-lemu-aot + lemu-aot-flush OK")
EOF

  wait "$pid" || true
  rm -f "$sock" "$aot"
}

test_binary "${BIN_DIR}/qemu-system-x86_64" x86_64
test_binary "${BIN_DIR}/qemu-system-aarch64" aarch64
test_binary "${BIN_DIR}/qemu-system-riscv64" riscv64
