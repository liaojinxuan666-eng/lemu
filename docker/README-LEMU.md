# LEMU — Cross-Architecture AOT + Snapshot `qemu-system`

基于 QEMU 11.1.92 改造的跨架构高性能全系统引擎，支持 **x86_64 ↔ AArch64** 双向运行，结合 **持久化 AOT TB 缓存（`.lemu-aot`）**、**`mapped-ram` CoW 内存快照秒级恢复（`.vmstate`）** 以及 **Docker 镜像一键转 MicroVM**。

## 端到端完整工作流（3 步跑通）

### 1. 构建多架构 LEMU 镜像（同时支持 x86_64 和 ARM64 宿主机）

```bash
docker build -f docker/Dockerfile -t lemu:latest .
# 或多架构构建：
docker buildx build --platform linux/amd64,linux/arm64 -f docker/Dockerfile -t lemu:latest .
```

### 2. 把任意跨架构 Docker 镜像一键转成 MicroVM rootfs

例如把 `python:3.12-slim`（`x86_64`）转成 ext4，并指定启动预热命令以采集 Python 解释器热点 TB：

```bash
./docker/lemu-oci2vm.sh \
  --image python:3.12-slim \
  --arch x86_64 \
  --out ./images/py312-x86_64.ext4 \
  --size-mb 512 \
  --warmup-cmd "python3 -c 'import json, re, hashlib; print(hashlib.sha256(b\"lemu\").hexdigest())'"
```

### 3. 离线预编译 + 捕获 CoW 内存快照（自动执行 QMP `lemu-aot-flush` + `migrate`）

```bash
docker run --rm \
  -v $(pwd)/images:/images \
  -v $(pwd)/aot-cache:/var/cache/lemu \
  --entrypoint lemu-precompile \
  lemu:latest \
  --arch x86_64 \
  --kernel /images/bzImage \
  --rootfs /images/py312-x86_64.ext4 \
  --append "init=/sbin/lemu-init" \
  --aot-file /var/cache/lemu/x86_64.lemu-aot \
  --snapshot /var/cache/lemu/x86_64.vmstate
```

### 4. 秒级冷启动（跳过内核引导 + 只读命中 AOT 预编译缓存）

```bash
docker run --rm -it \
  -v $(pwd)/images:/images \
  -v $(pwd)/aot-cache:/var/cache/lemu:ro \
  -e LEMU_GUEST_ARCH=x86_64 \
  -e LEMU_KERNEL=/images/bzImage \
  -e LEMU_ROOTFS=/images/py312-x86_64.ext4 \
  -e LEMU_APPEND="init=/sbin/lemu-init" \
  lemu:latest
```

## 新增 QMP / HMP 命令

- QMP `query-lemu-aot` / HMP `info lemu-aot`：实时查看 AOT 模式、缓存路径、命中率、录制数与回退数。
- QMP `lemu-aot-flush`：在 VM 运行或暂停时原子落盘当前录制的 `.lemu-aot` 缓存（无需退出进程）。
