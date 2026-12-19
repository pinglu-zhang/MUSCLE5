# Contributing to SuperMUSCLE

Thank you for your interest in contributing to **SuperMUSCLE**!

## Reporting Issues

Please open an issue at <https://github.com/pinglu-zhang/SuperMUSCLE/issues> and include:

1. Output of `supermuscle -version`
2. Exact command line used (including `-gpu` / `-gpu_device` if applicable)
3. OS, CPU model, compiler (`g++ --version`), and GPU/CUDA Toolkit version (`nvcc --version`, `nvidia-smi`) if using CUDA
4. Minimal reproducible input FASTA (if possible) and the `-log` file

## Development & Verification Guidelines

- **CPU/GPU Bit-Exactness**: Any change touching alignment, clustering, consistency, or progressive projection must preserve bit-for-bit (`SHA-256` identical) FASTA parity between `CPU_ONLY=1` and `-gpu` builds on Linux x86_64 GCC AVX2/FMA.
- **Keep `src/` Clean of CUDA Dependencies**: GPU integration hooks live in `gpu/integration/*.patch` and must apply cleanly with `patch --fuzz=0`.
- **Before Opening a Pull Request**:
  1. Build both `make -j"$(nproc)" CPU_ONLY=1 PORTABLE=1` and (if CUDA is available) `make -j"$(nproc)" PORTABLE=1`.
  2. Run smoke checks on `test_data/fa/BB11001` and `test_data/rdrp/rdrp.fa`.
  3. On CUDA machines, verify bit-exact parity with:
     ```bash
     python3 test_scripts/check_cuda_protein.py ./bin/supermuscle_cpu ./bin/supermuscle super5 test_data/rdrp/rdrp.fa --threads 16 --require-device-work
     ```

## License

By contributing to SuperMUSCLE, you agree that your contributions will be licensed under the **GNU General Public License v3.0** (see [`LICENSE`](LICENSE)).
