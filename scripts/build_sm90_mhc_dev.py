"""Build an isolated 0.2.9 TORCH_LIBRARY package; leave installed wheels unchanged."""
import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    package = args.output.resolve() / "deep_gemm"
    package.mkdir(parents=True, exist_ok=True)
    # Build under a fresh filename and replace atomically. Never copy through a
    # previous package's _C.so symlink or overwrite a library mapped by a test.
    spec = importlib.util.spec_from_file_location("dg_build_ext", root / "sgl_deep_gemm/build_ext.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    with tempfile.TemporaryDirectory(prefix="dg-build-", dir=args.output.resolve()) as tmp:
        library = Path(tmp) / "_C.so"
        build.build_extension(str(root), str(library), os.environ.get("CUDA_HOME", "/usr/local/cuda"))
        for source in (root / "sgl_deep_gemm").glob("*.py"):
            shutil.copy2(source, package / source.name)
        shutil.copy2(root / "sgl_deep_gemm/VERSION", package / "VERSION")
        for source in (root / "deep_gemm").glob("*.py"):
            if source.name != "__init__.py":
                shutil.copy2(source, package / source.name)
        for source in (root / "deep_gemm").iterdir():
            if source.is_dir() and source.name != "include" and not source.name.startswith("__"):
                shutil.copytree(source, package / source.name, dirs_exist_ok=True)
        for source, target in (
            (root / "deep_gemm/include/deep_gemm", "deep_gemm"),
            (root / "third-party/cutlass/include/cute", "cute"),
            (root / "third-party/cutlass/include/cutlass", "cutlass"),
            (root / "third-party/deep_jit/include/deep_jit", "deep_jit"),
        ):
            shutil.copytree(source, package / "include" / target, dirs_exist_ok=True)
        os.replace(library, package / "_C.so")
    print(f"Development package: {package}", flush=True)


if __name__ == "__main__":
    main()
