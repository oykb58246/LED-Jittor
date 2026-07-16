"""Print the exact Jittor runtime used by this reproduction project."""

import platform
import sys

import jittor as jt


def main() -> None:
    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    print(f"Jittor: {jt.__version__}")
    print(f"Compiler: {jt.compiler.cc_path}")
    print(f"CUDA available: {bool(jt.has_cuda)}")

    jt.flags.use_cuda = 1 if jt.has_cuda else 0
    x = jt.array([[1.0, 2.0], [3.0, 4.0]])
    result = (x * x).sum()
    result.sync()
    print(f"Tensor smoke result: {float(result.item()):.1f}")
    print(f"Active backend: {'CUDA' if jt.flags.use_cuda else 'CPU'}")


if __name__ == "__main__":
    main()
