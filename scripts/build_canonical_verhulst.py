'''
Build the C helper library of the canonical Verhulst et al. (2018) cochlea.

``cochlear_model2018.py`` loads ``tridiag.dll`` (Windows) or ``tridiag.so``
(Linux/macOS) from its own folder through ctypes. The repo's build.bat calls
``gcc``; this script instead uses the compiler setuptools finds (MSVC from
the Microsoft C++ Build Tools on Windows, gcc/clang elsewhere), so no MinGW
install is needed.

    python scripts/build_canonical_verhulst.py [path/to/Verhulstetal2018Model]
'''
import shutil
import sys
import tempfile
from pathlib import Path

from setuptools._distutils.ccompiler import new_compiler
from setuptools._distutils.sysconfig import customize_compiler

# Functions called from cochlear_model2018.py through ctypes.
EXPORTS = ['solve_tridiagonal', 'delay_line', 'calculate_g']


def build(model_dir):
    model_dir = Path(model_dir).resolve()
    source = model_dir / 'cochlea_utils.c'
    if not source.exists():
        raise FileNotFoundError(source)
    target = model_dir / ('tridiag.dll' if sys.platform == 'win32' else 'tridiag.so')
    compiler = new_compiler()
    customize_compiler(compiler)
    if sys.platform == 'win32':
        # MSVC: C11 for 'inline'; fast math as in build.bat (-O3 -ffast-math).
        args = ['/O2', '/fp:fast', '/std:c11']
    else:
        args = ['-O3', '-ffast-math', '-fPIC']
    with tempfile.TemporaryDirectory() as tmp:
        objects = compiler.compile([str(source)], output_dir=tmp, extra_postargs=args)
        out = Path(tmp) / target.name
        compiler.link_shared_object(objects, str(out), export_symbols=EXPORTS)
        shutil.copy2(out, target)
    print(f'Built {target}')
    return target


if __name__ == '__main__':
    default = Path(__file__).resolve().parents[2] / 'Verhulstetal2018Model'
    build(sys.argv[1] if len(sys.argv) > 1 else default)
