#!/usr/bin/env python3
"""
LEMU QMP Snapshot & AOT Controller (lemu-ctl.py)

Automates:
  1. capture: Boot cross-arch qemu-system in AOT record mode, wait for LEMU_READY
              on serial console, flush .lemu-aot via QMP `lemu-aot-flush`, and
              capture a mapped-ram CoW VM snapshot (.vmstate).
  2. restore: Restore a captured .vmstate snapshot alongside the read-only
              .lemu-aot cache in tens of milliseconds, skipping kernel boot.
  3. stats:   Query live AOT telemetry via QMP `query-lemu-aot`.
"""

import argparse
import json
import os
import select
import signal
import socket
import subprocess
import sys
import tempfile
import time


class QMPClient:
    def __init__(self, sock_path: str, timeout: float = 30.0):
        self.sock_path = sock_path
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(timeout)
        deadline = time.monotonic() + timeout
        while True:
            try:
                self.sock.connect(sock_path)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() > deadline:
                    raise TimeoutError(f"QMP socket not ready: {sock_path}")
                time.sleep(0.02)
        self.buf = b""
        # Read greeting and negotiate capabilities
        greeting = self._recv_msg()
        if "QMP" not in greeting:
            raise RuntimeError(f"Unexpected QMP greeting: {greeting}")
        self.cmd("qmp_capabilities")

    def _recv_msg(self) -> dict:
        while b"\n" not in self.buf:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise EOFError("QMP connection closed")
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return json.loads(line.decode("utf-8"))

    def cmd(self, execute: str, arguments: dict | None = None) -> dict:
        payload = {"execute": execute}
        if arguments:
            payload["arguments"] = arguments
        self.sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        while True:
            msg = self._recv_msg()
            if "event" in msg:
                continue
            if "error" in msg:
                raise RuntimeError(f"QMP {execute} failed: {msg['error']}")
            return msg.get("return", {})

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def build_base_cmd(args, qmp_sock: str, incoming_defer: bool = False) -> list[str]:
    if args.arch == "x86_64":
        cmd = [
            "qemu-system-x86_64",
            "-M", "microvm,x-option-roms=off,pit=off,pic=off,rtc=on",
            "-cpu", "max",
            "-accel", f"tcg,thread=multi,tb-size={args.tb_size}",
            "-smp", str(args.cpus),
            "-m", args.mem,
            "-kernel", args.kernel,
            "-append", f"console=ttyS0 root=/dev/vda rw reboot=t panic=-1 {args.append}".strip(),
            "-nographic",
            "-monitor", "none",
            "-qmp", f"unix:{qmp_sock},server,nowait",
        ]
    elif args.arch == "aarch64":
        cmd = [
            "qemu-system-aarch64",
            "-M", "virt,gic-version=3",
            "-cpu", "max",
            "-accel", f"tcg,thread=multi,tb-size={args.tb_size}",
            "-smp", str(args.cpus),
            "-m", args.mem,
            "-kernel", args.kernel,
            "-append", f"console=ttyAMA0 root=/dev/vda rw panic=-1 {args.append}".strip(),
            "-nographic",
            "-monitor", "none",
            "-qmp", f"unix:{qmp_sock},server,nowait",
        ]
    else:
        raise ValueError(f"Unsupported guest arch: {args.arch}")

    if args.initrd:
        cmd += ["-initrd", args.initrd]

    if args.rootfs:
        dev = "virtio-blk-device" if args.arch == "x86_64" else "virtio-blk-pci"
        cmd += [
            "-drive", f"id=root,file={args.rootfs},format=raw,if=none,cache=writeback",
            "-device", f"{dev},drive=root",
        ]

    if incoming_defer:
        cmd += ["-incoming", "defer"]

    return cmd


def enable_mapped_ram(qmp: QMPClient) -> None:
    try:
        qmp.cmd("migrate-set-capabilities", {
            "capabilities": [
                {"capability": "mapped-ram", "state": True},
            ]
        })
    except RuntimeError as e:
        print(f"[lemu-ctl] note: mapped-ram unavailable ({e}), using standard file migration",
              file=sys.stderr)


def wait_migration_done(qmp: QMPClient, timeout: float = 120.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st = qmp.cmd("query-migrate")
        status = st.get("status", "")
        if status == "completed":
            return
        if status in ("failed", "cancelled"):
            raise RuntimeError(f"Migration {status}: {st}")
        time.sleep(0.01)
    raise TimeoutError("Migration timed out")


def cmd_capture(args) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(args.aot_file)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.snapshot)), exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="lemu-qmp-") as tmpdir:
        qmp_sock = os.path.join(tmpdir, "qmp.sock")
        qemu_cmd = build_base_cmd(args, qmp_sock, incoming_defer=False)

        env = os.environ.copy()
        env["LEMU_AOT_FILE"] = args.aot_file
        env["LEMU_AOT_MODE"] = "record"
        env["LEMU_AOT_STATS"] = "1"

        print(f"[lemu-ctl] capturing AOT ({args.aot_file}) + snapshot ({args.snapshot})...",
              file=sys.stderr)
        t0 = time.monotonic()

        proc = subprocess.Popen(
            qemu_cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            env=env,
        )

        marker = args.ready_marker.encode("utf-8")
        buf = b""
        deadline = t0 + args.timeout
        ready = False

        try:
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"QEMU exited early with code {proc.returncode}")
                rlist, _, _ = select.select([proc.stdout], [], [], 0.1)
                if rlist:
                    chunk = os.read(proc.stdout.fileno(), 4096)
                    if not chunk:
                        break
                    sys.stderr.buffer.write(chunk)
                    sys.stderr.buffer.flush()
                    buf = (buf + chunk)[-8192:]
                    if marker in buf:
                        ready = True
                        break

            if not ready:
                raise TimeoutError(f"Timed out waiting for '{args.ready_marker}' on serial")

            t_boot = (time.monotonic() - t0) * 1000.0
            print(f"\n[lemu-ctl] guest reached {args.ready_marker} in {t_boot:.1f} ms; freezing VM...",
                  file=sys.stderr)

            qmp = QMPClient(qmp_sock)
            try:
                qmp.cmd("stop")
                flush_res = qmp.cmd("lemu-aot-flush")
                print(f"[lemu-ctl] {flush_res.get('human-readable-text', '').strip()}",
                      file=sys.stderr)

                enable_mapped_ram(qmp)
                snap_abs = os.path.abspath(args.snapshot)
                qmp.cmd("migrate", {"uri": f"file:{snap_abs}"})
                wait_migration_done(qmp)
                qmp.cmd("quit")
            finally:
                qmp.close()

            proc.wait(timeout=15)
            snap_mb = os.path.getsize(args.snapshot) / (1024 * 1024)
            aot_kb = os.path.getsize(args.aot_file) / 1024 if os.path.exists(args.aot_file) else 0
            print(f"[lemu-ctl] capture complete: snapshot={snap_mb:.1f} MB, aot={aot_kb:.1f} KB",
                  file=sys.stderr)
            return 0
        except Exception:
            proc.kill()
            proc.wait()
            raise


def cmd_restore(args) -> int:
    snap_abs = os.path.abspath(args.snapshot)
    if not os.path.exists(snap_abs):
        print(f"[lemu-ctl] snapshot not found: {snap_abs}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="lemu-qmp-") as tmpdir:
        qmp_sock = os.path.join(tmpdir, "qmp.sock")
        qemu_cmd = build_base_cmd(args, qmp_sock, incoming_defer=True)

        env = os.environ.copy()
        env["LEMU_AOT_FILE"] = args.aot_file
        env["LEMU_AOT_MODE"] = args.aot_mode
        env["LEMU_AOT_STATS"] = "1"

        t0 = time.monotonic()
        proc = subprocess.Popen(qemu_cmd, env=env)

        def forward_sig(signum, _frame):
            proc.send_signal(signum)

        signal.signal(signal.SIGINT, forward_sig)
        signal.signal(signal.SIGTERM, forward_sig)

        try:
            qmp = QMPClient(qmp_sock)
            try:
                enable_mapped_ram(qmp)
                qmp.cmd("migrate-incoming", {"uri": f"file:{snap_abs}"})
                wait_migration_done(qmp)
                qmp.cmd("cont")
            finally:
                qmp.close()

            elapsed_ms = (time.monotonic() - t0) * 1000.0
            print(f"[lemu-ctl] restored VM snapshot + AOT cache in {elapsed_ms:.1f} ms",
                  file=sys.stderr)
            return proc.wait()
        except Exception:
            proc.kill()
            proc.wait()
            raise


def cmd_stats(args) -> int:
    qmp = QMPClient(args.qmp_sock, timeout=5.0)
    try:
        res = qmp.cmd("query-lemu-aot")
        print(res.get("human-readable-text", "").strip())
    finally:
        qmp.close()
    return 0


def add_vm_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--arch", required=True, choices=["x86_64", "aarch64"])
    p.add_argument("--kernel", required=True)
    p.add_argument("--initrd", default="")
    p.add_argument("--rootfs", default="")
    p.add_argument("--aot-file", required=True)
    p.add_argument("--snapshot", required=True)
    p.add_argument("--cpus", type=int, default=os.cpu_count() or 2)
    p.add_argument("--mem", default="1024M")
    p.add_argument("--tb-size", type=int, default=512)
    p.add_argument("--append", default="")


def main() -> int:
    parser = argparse.ArgumentParser(description="LEMU QMP Snapshot & AOT Controller")
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_cap = sub.add_parser("capture", help="Boot VM, flush AOT, and save CoW snapshot")
    add_vm_args(p_cap)
    p_cap.add_argument("--ready-marker", default="LEMU_READY")
    p_cap.add_argument("--timeout", type=float, default=180.0)
    p_cap.set_defaults(func=cmd_capture)

    p_res = sub.add_parser("restore", help="Fast-restore VM snapshot with AOT cache")
    add_vm_args(p_res)
    p_res.add_argument("--aot-mode", default="load", choices=["load", "hybrid"])
    p_res.set_defaults(func=cmd_restore)

    p_st = sub.add_parser("stats", help="Query live AOT stats from a running VM")
    p_st.add_argument("--qmp-sock", required=True)
    p_st.set_defaults(func=cmd_stats)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
