import os

from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

DEBUG_BUILD = os.environ.get("SONOLUS_OPT_DEBUG_BUILD") == "1"

compiler_directives = {
    "language_level": "3",
    "cdivision": True,
    "boundscheck": DEBUG_BUILD,
    "wraparound": DEBUG_BUILD,
}

extensions = [
    Extension(
        "sonolus.backend._opt.*",
        ["sonolus/backend/_opt/*.pyx"],
        language="c++",
        include_dirs=["sonolus/backend/_opt"],
        undef_macros=["NDEBUG"] if DEBUG_BUILD else [],
    ),
    Extension(
        "sonolus.script.internal._context_state",
        ["sonolus/script/internal/_context_state.pyx"],
        language="c++",
        undef_macros=["NDEBUG"] if DEBUG_BUILD else [],
    ),
]


class BuildExt(build_ext):
    def build_extension(self, ext):
        if ext.name != "sonolus.backend._opt.kernels":
            return super().build_extension(ext)

        # Match Python's rounding in constant folds. Fusing a multiply-add can
        # turn an exact zero into a nonzero, and pow(x, 2) can differ from x * x.
        flags = ["/fp:strict"] if self.compiler.compiler_type == "msvc" else ["-ffp-contract=off", "-fno-builtin-pow"]
        original = ext.extra_compile_args
        ext.extra_compile_args = [*original, *flags]
        try:
            return super().build_extension(ext)
        finally:
            ext.extra_compile_args = original


setup(
    cmdclass={"build_ext": BuildExt},
    ext_modules=cythonize(
        extensions,
        compiler_directives=compiler_directives,
    ),
)
