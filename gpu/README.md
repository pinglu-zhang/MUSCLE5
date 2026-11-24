# One MUSCLE5 executable with optional A100 acceleration

Build once from the repository root on Linux. The tested toolchain is GCC 9.4 on an AVX2/FMA host, GNU Make, GNU ld, GNU patch and CUDA 12.6. All three make entry points (the repository root, `gpu/` and `src/Makefile.cuda`) produce the same `bin/muscle`.

```bash
make -j16 CUDA_HOME=/usr/local/cuda CUDA_ARCH=80
./bin/muscle -align  proteins.fa -threads 32 -output cpu-align.afa
./bin/muscle -super5 proteins.fa -threads 32 -output cpu-super5.afa
CUDA_VISIBLE_DEVICES=0 ./bin/muscle -align  proteins.fa -threads 32 -gpu -output gpu-align.afa
CUDA_VISIBLE_DEVICES=0 ./bin/muscle -super5 proteins.fa -threads 32 -gpu -output gpu-super5.afa
```

CPU is the default even on hosts with a visible GPU. The binary contains both backends. It registers the CUDA kernels and initializes the device backend only after the command parser reads `-gpu` for an alignment command. GPU eligibility and CPU fallback follow the same rules for both commands. The CUDA runtime is linked statically; a CPU invocation does not require the CUDA toolkit or NVIDIA driver at runtime.

## Source and build layout

The tracked CPU sources, headers, project file and option list in `src/` are shared with the CPU baseline. The unified build writes objects and three private integration copies to `obj/muscle/`. Patches in `gpu/integration/` insert dispatch at the posterior, consistency and centroid loops in these copies. The build also gives its private copy of the option parser the extra `-gpu` flag.

- `cuda_posteriors.cu` and `cuda_consistency.cu` implement the device kernels. `cuda_pairs.cpp` owns batching, transfers and fallback for ineligible pairs.
- `dispatch.cpp` selects the backend after command-line parsing. `on_demand.ld` and `on_demand.cpp` defer the linked CUDA runtime and kernel constructors until that selection. The ELF loader starts and exits normally for CPU runs.
- `reference_post.cpp` and `bridge_schedule.cpp` reuse file-local CPU definitions for verification and scheduling. Each original implementation is compiled once.

The GPU log reports work and transfer counts. To compare default, GPU and instrumented GPU execution with the same program on an eligible protein data set:

```bash
CUDA_VISIBLE_DEVICES=0 python3 test_scripts/check_cuda_protein.py ./bin/muscle ./bin/muscle align proteins.fa --threads 32 --require-device-work
```
