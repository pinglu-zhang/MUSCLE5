# CUDA GPU Acceleration Guide

SuperMUSCLE embeds an opt-in CUDA backend directly inside the single `bin/supermuscle` binary while keeping CPU execution as the zero-dependency default.

---

## 1. Enabling GPU Acceleration

```bash
# Default GPU (device 0)
supermuscle -super5 superfamily.fa -threads 32 -gpu -output aligned.afa

# Explicit GPU index on multi-GPU servers
supermuscle -super5 superfamily.fa -threads 32 -gpu -gpu_device 2 -output aligned.afa

# Alternative: restrict visible GPU via environment variable
CUDA_VISIBLE_DEVICES=2 supermuscle -super5 superfamily.fa -threads 32 -gpu -output aligned.afa
```

### Zero Driver Dependency for CPU Runs
When `-gpu` is **not** passed, SuperMUSCLE never initializes the CUDA runtime or touches NVIDIA drivers (enforced at link time by `gpu/on_demand.ld`). The exact same unified executable runs cleanly on CPU-only compute nodes.

---

## 2. Understanding GPU Startup Messages

When `-gpu` is passed (and `-quiet` is not set), SuperMUSCLE prints **one concise status line** to `stderr` (and `-log`):

| Startup Message | Meaning |
| :--- | :--- |
| `GPU: CUDA device 0 (NVIDIA RTX PRO 6000, 95.0 GiB)` | CUDA device validated and active; eligible stages will execute on GPU. |
| `GPU: skipped (workload below GPU threshold, using CPU)` | Input is too small/short to amortize GPU launch overhead; SIMD/OpenMP CPU is faster and produces identical output. |
| `GPU: skipped (-mega profile inputs use CPU)` | Structural `-mega` profile mode currently runs on CPU. |
| `GPU warning: <stage> fell back to CPU (<reason>)` | Non-fatal runtime issue in a stage (e.g., transient VRAM exhaustion); automatically fell back to bit-identical CPU execution. |

---

## 3. Hardware-Adaptive Runtime Planning

Once active, the GPU backend queries live hardware properties from the selected device:
- **Streaming Multiprocessor (SM) count** → scales concurrent worker streams and kernel launch grids.
- **L2 cache capacity** → sizes sparse consistency bridge slices to ~75% of L2 to minimize DRAM thrashing.
- **Live free VRAM (`cudaMemGetInfo`)** → dynamically scales batch sizes, Pair-HMM workspaces, and memory pool release thresholds across consumer (`8–24 GiB`) and datacenter (`40–96+ GiB`) GPUs.

If you share a GPU with other jobs and want to cap the VRAM budget SuperMUSCLE plans for:

```bash
MUSCLE_CUDA_VRAM_CAP_MIB=16384 supermuscle -super5 superfamily.fa -threads 16 -gpu -output aligned.afa
```

---

## 4. Multi-GPU Parallelism for Perturbation Ensembles

Each `supermuscle -gpu` process targets one GPU (`-gpu_device N`). To saturate a 4-GPU or 8-GPU node when running perturbation ensembles (e.g., 25 replicates), launch one replicate per GPU in parallel:

```bash
#!/usr/bin/env bash
set -euo pipefail
mkdir -p reps

# Run 4 perturbation seeds concurrently across GPUs 0, 1, 2, 3
for gpu in 0 1 2 3; do
    seed=$((gpu + 1))
    supermuscle -super5 superfamily.fa -perm all -perturb "$seed" \
        -threads 16 -gpu -gpu_device "$gpu" -log "reps/seed_${seed}.log" \
        -output "reps/@.afa" &
done
wait
```

Or use **`superphylo run -i superfamily.fa -o out --gpus 0,1,2,3 -t 16`** to schedule all 25 replicates automatically across your GPUs with checkpointing and resume.

---

## 5. Inspecting Detailed GPU Telemetry (`-log`)

Pass `-log run.log` to record per-stage GPU execution counts, banded Pair-HMM retries, consistency passes, and total `H2D` / `D2H` PCIe transfer volume:

```bash
supermuscle -super5 test_data/rdrp/rdrp.fa -threads 16 -gpu -log rdrp_gpu.log -output rdrp.afa
grep "^CUDA" rdrp_gpu.log
```

---

## 6. Auditing Bit-for-Bit CPU/GPU Reproducibility

On reference Linux x86_64 GCC AVX2/FMA builds, every GPU-accelerated stage matches the CPU baseline **bit-for-bit (`SHA-256` identical FASTA)**.

You can verify exact parity on any input using the bundled verification script:

```bash
# Build independent pure-CPU and unified CUDA binaries
make -j16 CPU_ONLY=1 PORTABLE=1 TARGET=bin/supermuscle_cpu
make -j16 PORTABLE=1 TARGET=bin/supermuscle

# Run 3-way check: CPU_ONLY vs -gpu vs MUSCLE_CUDA_VERIFY=1
CUDA_VISIBLE_DEVICES=0 python3 test_scripts/check_cuda_protein.py \
    ./bin/supermuscle_cpu ./bin/supermuscle super5 test_data/rdrp/rdrp.fa \
    --threads 16 --require-device-work
```

Developer diagnostic environment variables (only for benchmarking/regression auditing, not needed for production runs):

| Variable | Effect |
| :--- | :--- |
| `MUSCLE_CUDA_VERIFY=1` | Forces GPU kernels on eligible sizes and cross-checks every posterior matrix, k-mer ranking, consistency pass, profile join, and projection against the host CPU reference. |
| `MUSCLE_CUDA_VERIFY_CONS=1` | Cross-checks sparse consistency iterations only. |
| `MUSCLE_CUDA_TIMING=1` | Logs per-batch kernel, packing, and transfer timings. |
| `MUSCLE_CUDA_VRAM_CAP_MIB=<MiB>` | Caps the VRAM budget used by runtime planners. |

For low-level CUDA kernel layout and build internals, see [`gpu/README.md`](../gpu/README.md).
