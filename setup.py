"""Zero-dependency setuptools build script compiling libqldpc_fusion.so (C++20)."""
from __future__ import annotations

import os
import pathlib
import platform
import subprocess
import tempfile
from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

ROOT = pathlib.Path(__file__).resolve().parent

CORE_SRCS = [
    "src/gf2.cpp",
    "src/tanner_graph.cpp",
    "src/css_code.cpp",
    "src/dem_loader.cpp",
    "src/b8_io.cpp",
    "src/feed.cpp",
    "src/decoder.cpp",
    "src/sliding_window.cpp",
    "src/stats.cpp",
    "src/benchmark.cpp",
    "src/c_api.cpp",
]

BASE_FLAGS = [
    "-std=c++20",
    "-O3",
    "-DNDEBUG",
    "-fno-math-errno",
    "-Wall",
    "-Wextra",
    "-Wpedantic",
    "-Wshadow",
    "-fPIC",
    "-Iinclude",
]


def _is_x86_64() -> bool:
    return platform.machine().lower() in {"x86_64", "amd64"}


def _is_arm64() -> bool:
    return platform.machine().lower() in {"arm64", "aarch64"}


def _compile_shared_lib(out_path: pathlib.Path) -> None:
    cxx = os.environ.get("CXX", "g++")
    dispatch = os.environ.get("QLDPC_RUNTIME_DISPATCH", "0") == "1"
    portable = os.environ.get("QLDPC_PORTABLE", "0") == "1"

    out_path.parent.mkdir(parents=True, exist_ok=True)

    if dispatch and _is_x86_64():
        base_arch = ["-mno-avx", "-mno-avx2", "-mno-avx512f"]
        defs = ["-DQLDPC_RUNTIME_DISPATCH", "-DQLDPC_BUILD_SHARED"]
        with tempfile.TemporaryDirectory(prefix="qldpc_obj_") as td:
            td_path = pathlib.Path(td)
            objs: list[str] = []

            def compile_tu(src: str, extra_flags: list[str]) -> None:
                obj = td_path / (pathlib.Path(src).stem + ".o")
                cmd = [cxx, *BASE_FLAGS, *extra_flags, *defs, "-c", src, "-o", str(obj)]
                subprocess.check_call(cmd, cwd=str(ROOT))
                objs.append(str(obj))

            for src in CORE_SRCS:
                compile_tu(src, base_arch)
            compile_tu("src/simd_dispatch.cpp", base_arch)
            compile_tu("src/simd_scalar.cpp", base_arch)
            compile_tu("src/simd_avx2.cpp", ["-mavx2", "-mfma", "-mno-avx512f"])
            compile_tu("src/simd_avx512.cpp", ["-mavx512f"])

            link_cmd = [cxx, *BASE_FLAGS, *base_arch, "-shared", *objs, "-o", str(out_path), "-pthread"]
            subprocess.check_call(link_cmd, cwd=str(ROOT))
        return

    cmd = [cxx, *BASE_FLAGS]
    if dispatch:
        cmd.append("-DQLDPC_RUNTIME_DISPATCH")
    elif not portable and not _is_arm64():
        cmd.append("-march=native")
    elif not portable and _is_arm64():
        # Apple Silicon / ARM64 NEON is enabled by default in the baseline AArch64 ISA.
        pass

    extra_srcs = ["src/simd_dispatch.cpp", "src/simd_scalar.cpp"] if dispatch else []
    cmd += [
        "-shared",
        "-DQLDPC_BUILD_SHARED",
        *CORE_SRCS,
        *extra_srcs,
        "-o",
        str(out_path),
        "-pthread",
    ]
    subprocess.check_call(cmd, cwd=str(ROOT))


class BuildPyWithNativeLib(_build_py):
    def run(self) -> None:
        super().run()
        pkg_dir = pathlib.Path(self.build_lib) / "qldpc_fusion"
        _compile_shared_lib(pkg_dir / "libqldpc_fusion.so")
        if self.editable_mode:
            src_pkg_dir = ROOT / "python" / "qldpc_fusion"
            _compile_shared_lib(src_pkg_dir / "libqldpc_fusion.so")


setup(
    name="qldpc-fusion",
    version="7.2.0",
    package_dir={"": "python"},
    packages=["qldpc_fusion"],
    package_data={"qldpc_fusion": ["*.so"]},
    include_package_data=True,
    cmdclass={"build_py": BuildPyWithNativeLib},
    zip_safe=False,
)
