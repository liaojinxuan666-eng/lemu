#!/usr/bin/env python3
"""
LEMU Online Background Native-izer Daemon (lemu-watch.py)

Periodically connects to a running LEMU VM's QMP socket, triggers atomic
`lemu-aot-flush` (which flushes both .lemu-aot and LEMU_NATIVE_PROFILE),
and asynchronously recompiles lemu-native.so whenever new hot blocks appear.
Uses atomic temp-file + os.replace() so running/future VMs never read a partial .so.
"""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time


class SimpleQMP:
    def __init__(self, sock_path: str, timeout: float = 5.0):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(timeout)
        self.sock.connect(sock_path)
        self.buf = b""
        self._recv()  # greeting
        self.cmd("qmp_capabilities")

    def _recv(self) -> dict:
        while b"\n" not in self.buf:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise EOFError("QMP closed")
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return json.loads(line.decode("utf-8"))

    def cmd(self, execute: str) -> dict:
        self.sock.sendall((json.dumps({"execute": execute}) + "\n").encode("utf-8"))
        while True:
            msg = self._recv()
            if "event" in msg:
                continue
            if "error" in msg:
                raise RuntimeError(str(msg["error"]))
            return msg.get("return", {})

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description="LEMU Online Background Native-izer")
    ap.add_argument("--qmp-sock", required=True, help="Running VM QMP Unix socket path")
    ap.add_argument("--profile", required=True, help="LEMU_NATIVE_PROFILE JSONL path")
    ap.add_argument("--out", required=True, help="Output lemu-native.so path")
    ap.add_argument("--include-dir", default="/opt/lemu/include", help="LEMU include dir")
    ap.add_argument("--interval", type=float, default=30.0, help="Poll interval in seconds")
    ap.add_argument("--once", action="store_true", help="Run one flush+compile cycle and exit")
    ap.add_argument("--portable", action="store_true", help="Build portable .so without -march=native")
    args = ap.parse_args()

    nat_bin = "lemu-nativeize"
    local_nat = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lemu-nativeize.py")
    if os.path.exists(local_nat):
        nat_bin = local_nat

    inc_dir = args.include_dir if os.path.isdir(args.include_dir) else "include"
    running = True

    def stop_handler(_sig, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop_handler)
    signal.signal(signal.SIGTERM, stop_handler)

    last_size = -1
    print(f"[lemu-watch] monitoring {args.qmp_sock} -> {args.out} (interval={args.interval}s)",
          file=sys.stderr)

    while running:
        try:
            if os.path.exists(args.qmp_sock):
                qmp = SimpleQMP(args.qmp_sock)
                try:
                    res = qmp.cmd("lemu-aot-flush")
                    msg = res.get("human-readable-text", "").strip()
                    if msg:
                        print(f"[lemu-watch] QMP flush: {msg}", file=sys.stderr)
                finally:
                    qmp.close()

            if os.path.exists(args.profile):
                cur_size = os.path.getsize(args.profile)
                if cur_size > 0 and cur_size != last_size:
                    tmp_so = f"{args.out}.tmp.{os.getpid()}"
                    cmd = [sys.executable, nat_bin, "--profile", args.profile,
                           "--out", tmp_so, "--include-dir", inc_dir]
                    if args.portable:
                        cmd.append("--portable")
                    proc = subprocess.run(cmd, capture_output=True, text=True)
                    if proc.returncode == 0 and os.path.exists(tmp_so):
                        os.replace(tmp_so, args.out)
                        last_size = cur_size
                        print(f"[lemu-watch] atomically updated {args.out} "
                              f"(profile={cur_size} bytes)", file=sys.stderr)
                    else:
                        if os.path.exists(tmp_so):
                            os.unlink(tmp_so)
                        if proc.stderr.strip():
                            print(f"[lemu-watch] {proc.stderr.strip()}", file=sys.stderr)
        except Exception as e:
            print(f"[lemu-watch] cycle warning: {e}", file=sys.stderr)

        if args.once:
            break
        time.sleep(args.interval)

    return 0


if __name__ == "__main__":
    sys.exit(main())
