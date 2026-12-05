# LEMU — Cross-Architecture AOT-Accelerated `qemu-system`

基于 QEMU 11.1.92 改造的跨架构高性能全系统模拟器，支持 **x86_64 ↔ AArch64** 双向运行，结合 **持久化 AOT TB 缓存（`.lemu-aot`）** 与 **Docker 化构建/预热流水线**。

## 核心改动清单

- `include/exec/lemu-aot.h` / `accel/tcg/lemu-aot.c`：
  - 基于 `CF_PCREL` 与 128-bit Guest 指令内容哈希的两级 O(1) AOT 查找表（抗 KASLR、防 SMC 自修改代码）。
  - 基于二进制代码锚点偏移的免符号表 Helper 解析，配合 `x86_64`（`REL32`/`ABS64`）与 `AArch64`（`B/BL imm26` + 4 指令 `MOVZ/MOVK imm64`）双后端重定位修补器。
  - 无锁只读 `mmap` 查询（完美适配 MTTCG 多线程），以及原子写盘（`tmp + rename`）。
- `accel/tcg/translate-all.c` & `accel/tcg/tcg-all.c`：在 `tb_gen_code()` 前置 AOT 命中快路径，命中直接跳过解码、IR 优化、寄存器分配与后端代码生成。
- `tcg/x86_64/tcg-target.c.inc` & `tcg/aarch64/tcg-target.c.inc`：在 `tcg_out_branch` / `tcg_out_call_int` / `tcg_out_exit_tb` 录制极轻量重定位元数据。
- `docker/`：多架构 Docker 构建、离线预编译与容器运行入口。

## 快速上手

### 1. 构建多架构 Docker 镜像（同时支持 x86_64 与 ARM64 宿主机）

```bash
# 本机单架构构建
docker build -f docker/Dockerfile -t lemu:latest .

# 或用 buildx 同时打 amd64 + arm64 双架构镜像
docker buildx build --platform linux/amd64,linux/arm64 -f docker/Dockerfile -t lemu:latest .
```

### 2. 离线预编译内核与系统镜像（生成 `.lemu-aot` 缓存层）

以 **ARM64 宿主机跑 x86_64 Linux** 为例（反过来只需改 `--arch aarch64`）：

```bash
docker run --rm \
  -v $(pwd)/images:/images \
  -v $(pwd)/aot-cache:/var/cache/lemu \
  --entrypoint lemu-precompile \
  lemu:latest \
  --arch x86_64 \
  --kernel /images/bzImage \
  --initrd /images/initramfs.cpio.gz \
  --append "rdinit=/init-warmup-and-poweroff" \
  --bench
```

运行完成后会在 `aot-cache/x86_64.lemu-aot` 生成预编译缓存，并直接输出冷启动录制与 AOT 热启动耗时及命中率统计。

### 3. 直接作为带预编译层的容器运行

```bash
docker run --rm -it \
  -v $(pwd)/images:/images \
  -v $(pwd)/aot-cache:/var/cache/lemu:ro \
  -e LEMU_GUEST_ARCH=x86_64 \
  -e LEMU_AOT_MODE=load \
  lemu:latest \
  -kernel /images/bzImage -initrd /images/initramfs.cpio.gz -append "console=ttyS0"
```

## 环境变量控制

| 变量 | 说明 | 默认值 |
| --- | --- | --- |
| `LEMU_AOT_FILE` | `.lemu-aot` 缓存文件路径 | 空（关闭 AOT） |
| `LEMU_AOT_MODE` | `load`（只读加载）/ `record`（录制）/ `hybrid`（加载并增量合并） | `load` |
| `LEMU_AOT_STATS` | 设为 `1` 在退出时输出命中率、录制数与回退统计 | `0` |
| `LEMU_GUEST_ARCH` | 容器入口默认目标架构（`x86_64` 或 `aarch64`） | 自动选跨架构 |
