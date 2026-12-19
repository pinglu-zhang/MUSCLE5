# Installation & Build Guide

SuperMUSCLE compiles into a single self-contained Linux x86_64 executable (`bin/supermuscle`) alongside a compatibility symlink (`bin/muscle`).

---

## 1. System Requirements

| Component | Requirement |
| :--- | :--- |
| **Operating System** | Linux x86_64 |
| **CPU** | x86_64 with `AVX2` and `FMA` instruction sets (Intel Haswell 2013+ / AMD Excavator 2015+) |
| **Host Build Tools** | `g++` (GCC 9.4+ recommended), `make`, GNU `ld`, GNU `patch`, `sed` |
| **CUDA Toolkit** *(optional)* | CUDA Toolkit 12.x (`nvcc` + `libcudart_static.a`) for unified CPU+GPU builds |
| **NVIDIA Driver** *(runtime, optional)* | Only required when passing `-gpu`; default CPU runs require **no NVIDIA driver or CUDA runtime** |

Check your toolchain before building:

```bash
g++ --version
make --version
lscpu | grep -E "avx2|fma"
nvcc --version        # optional, only for CUDA builds
nvidia-smi            # optional, only on GPU nodes
```

---

## 2. Building from Source

Clone the repository and choose the build mode that matches your target environment:

```bash
git clone https://github.com/pinglu-zhang/SuperMUSCLE.git
cd SuperMUSCLE
```

### Option A: Unified CPU + CUDA Binary (Local Workstation / Single GPU Server)

Auto-detects your local GPU compute capability via `nvidia-smi` (falls back to `sm_80` on headless build nodes) and compiles with `-march=native`:

```bash
make -j"$(nproc)" CUDA_HOME=/usr/local/cuda
```

### Option B: Portable Multi-Architecture Build (HPC Clusters / Distribution)

Use `PORTABLE=1` whenever the binary will run on **different CPU generations or multiple NVIDIA GPU models**. It sets `-march=x86-64-v3` (portable AVX2+FMA, avoiding AVX-512 `Illegal instruction` crashes on older nodes) and embeds SASS for `sm_75` through `sm_120` plus PTX:

```bash
make -j"$(nproc)" PORTABLE=1
```

### Option C: Pure CPU Build (No CUDA Toolkit Required)

```bash
# Native to current machine
make -j"$(nproc)" CPU_ONLY=1

# Portable across any AVX2+FMA x86_64 Linux cluster
make -j"$(nproc)" CPU_ONLY=1 PORTABLE=1
```

### Option D: Custom GPU Targets or Compiler Arch Flags

```bash
# Specific single GPU architecture (e.g., A100 = 80, RTX 4090/L40S = 89, H100 = 90, Blackwell = 120)
make -j"$(nproc)" CUDA_ARCH=80

# Specific list of GPU architectures
make -j"$(nproc)" CUDA_ARCHS="80 86 89 90"

# Custom CPU architecture flags
make -j"$(nproc)" ARCH_FLAGS="-march=x86-64-v3"
```

---

## 3. Installing to `PATH`

Install `supermuscle` (and the `muscle` compatibility symlink) system-wide or into a user prefix:

```bash
# System-wide (/usr/local/bin)
sudo make install PREFIX=/usr/local

# User-local (no root required)
make install PREFIX="$HOME/.local"
export PATH="$HOME/.local/bin:$PATH"
```

To clean all build artifacts:

```bash
make clean
```

---

## 4. Docker Container Build

A multi-stage [`Dockerfile`](../Dockerfile) is included at the repository root:

```bash
# Pure-CPU portable image
docker build -t supermuscle:latest .
docker run --rm -v "$PWD:/data" supermuscle:latest -super5 /data/input.fa -threads 16 -output /data/aln.afa

# Unified CPU + CUDA image (requires NVIDIA Container Toolkit at runtime)
docker build \
  --build-arg BASE_IMAGE=nvidia/cuda:12.6.3-devel-ubuntu22.04 \
  --build-arg RUNTIME_IMAGE=ubuntu:22.04 \
  --build-arg BUILD_ARGS="PORTABLE=1" \
  -t supermuscle:cuda .

docker run --rm --gpus all -v "$PWD:/data" supermuscle:cuda \
  -super5 /data/input.fa -threads 16 -gpu -output /data/aln.afa
```

---

## 5. Verifying Your Installation

Run these quick checks using the datasets bundled in `test_data/`:

```bash
# 1. Version & CLI help
./bin/supermuscle -version
./bin/supermuscle -h

# 2. Small protein alignment (-align)
./bin/supermuscle -align test_data/fa/BB11001 -threads 4 -output /tmp/bb11001.afa

# 3. Medium protein superfamily alignment (-super5)
./bin/supermuscle -super5 test_data/rdrp/rdrp.fa -threads 16 -output /tmp/rdrp_cpu.afa

# 4. Optional: verify SHA-256 bit-identical GPU output (unified CUDA build)
./bin/supermuscle -super5 test_data/rdrp/rdrp.fa -threads 16 -gpu -output /tmp/rdrp_gpu.afa
sha256sum /tmp/rdrp_cpu.afa /tmp/rdrp_gpu.afa
```

Expected output of `-version`:

```text
SuperMUSCLE 1.0.0 (based on MUSCLE 5.3).linux64 [<git-rev>]
Built <Date> <Time>
```
