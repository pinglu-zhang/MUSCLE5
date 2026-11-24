"""Compare the ordinary and instrumented CUDA paths with a fixed CPU executable."""
import argparse
import filecmp
import os
from pathlib import Path
import re
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("cuda", type=Path)
    parser.add_argument("mode", choices=("align", "super5"))
    parser.add_argument("fasta", type=Path)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--require-device-work", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OMP_DYNAMIC="FALSE")
    env.pop("MUSCLE_CUDA_VERIFY", None)
    env.pop("MUSCLE_CUDA_VERIFY_CONS", None)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        reference = root / "cpu.afa"
        for name in ("cpu", "gpu", "verified"):
            output, log = root / (name + ".afa"), root / (name + ".log")
            cmd = [str((args.cpu if name == "cpu" else args.cuda).resolve()),
                   "-" + args.mode, str(args.fasta.resolve()), "-threads", str(args.threads),
                   "-output", str(output), "-log", str(log)]
            run_env = env.copy()
            if name != "cpu":
                cmd.append("-gpu")
            if name == "verified":
                run_env["MUSCLE_CUDA_VERIFY"] = "1"
            subprocess.run(cmd, env=run_env, check=True)
            if name == "cpu":
                continue
            if not filecmp.cmp(str(reference), str(output), shallow=False):
                raise SystemExit(name + " FASTA differs from CPU")
            text = log.read_text()
            counts = re.findall(r"CUDA (?:posterior batch|center trials): (\d+)/", text)
            if args.require_device_work and not any(int(n) for n in counts):
                raise SystemExit(name + " completed no pairs on the GPU")
            print(name + " FASTA is byte-identical to CPU", flush=True)


if __name__ == "__main__":
    main()
