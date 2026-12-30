"""Zero-dependency setuptools build script compiling libqldpc_fusion.so (C++20)."""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys
from setuptools import setup
from setuptools.dist import Distribution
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


def _compile_shared_lib(out_path: pathlib.Path) -> None:
    cxx = os.environ.get("CXX", "g++")
    portable = os.environ.get("QLDPC_PORTABLE", "0") == "1"
    cmd = [
        cxx,
        "-std=c++20",
        "-O3",
    ]
    if not portable:
        cmd.append("-march=native")
    cmd += [
        "-DNDEBUG",
        "-fno-math-errno",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Wshadow",
        "-fPIC",
        "-shared",
        "-DQLDPC_BUILD_SHARED",
        "-Iinclude",
        *CORE_SRCS,
        "-o",
        str(out_path),
        "-pthread",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(cmd, cwd=str(ROOT))


class BuildPyWithNativeLib(_build_py):
    def run(self) -> None:
        super().run()
        pkg_dir = pathlib.Path(self.build_lib) / "qldpc_fusion"
        _compile_shared_lib(pkg_dir / "libqldpc_fusion.so")
        if self.editable_mode:
            src_pkg_dir = ROOT / "python" / "qldpc_fusion"
            _compile_shared_lib(src_pkg_dir / "libqldpc_fusion.so")


class BinaryDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        return True


setup(
    distclass=BinaryDistribution,
    name="qldpc-fusion",
    version="7.1.1",
    package_dir={"": "python"},
    packages=["qldpc_fusion"],
    package_data={"qldpc_fusion": ["*.so"]},
    include_package_data=True,
    cmdclass={"build_py": BuildPyWithNativeLib},
    zip_safe=False,
)
