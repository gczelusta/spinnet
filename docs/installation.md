# Installation

Requires Python ≥ 3.11.

```bash
pip install .            # core: numpy, networkx, quimb, pynauty, matplotlib -- MI/RDM numerics and drawing
pip install .[engine]    # + sympy: general engine (arbitrary spins/holonomies)
pip install .[circuits]  # + pennylane: compiling networks to circuits
pip install .[kahypar]   # + kahypar: better cotengra paths for large, high-treewidth networks
pip install .[all]       # all of the above
```

With `uv`, from another project:

```bash
uv add --editable /path/to/spinnet          # live-editable path dependency
uv add /path/to/spinnet/dist/spinnet-0.1.0-py3-none-any.whl   # frozen wheel
```

## Platform notes

- **A C compiler for `pynauty`.** `pynauty` (the `nauty` bindings, a core
  dependency) publishes a binary wheel only for CPython 3.12 on x86_64 Linux
  with glibc ≥ 2.39. Everywhere else, including every Mac, pip or uv builds
  it from source, which needs a C compiler and `make`: on macOS the Xcode
  Command Line Tools (`xcode-select --install`), on Debian/Ubuntu
  `sudo apt install build-essential`. `pynauty` supports only Linux and
  other Unix systems; on Windows, use WSL.
- **Intel Macs** (or an x86_64 Python under Rosetta;
  `python -c "import platform; print(platform.machine())"` prints `x86_64`
  there and `arm64` on Apple Silicon). `quimb` needs `numba`, and
  `numba`/`llvmlite` stopped publishing Intel macOS wheels after numba 0.62
  and llvmlite 0.45. Without a constraint the installer takes the newest
  release and tries to build `llvmlite` from source, which fails unless a
  matching LLVM is installed. Use Python ≤ 3.13 and pin `llvmlite<0.46`:
  `pip install "llvmlite<0.46" .`, or `uv add "llvmlite<0.46"` in a uv
  project. The resolver then picks numba 0.62.x, llvmlite 0.45.x and
  numpy 2.3.x, all with Intel wheels. Alternatively, install numba from
  conda-forge, which still builds it for Intel macOS. Apple Silicon needs
  nothing special.

## Tests

```bash
python tests/test_mi.py      # or: pytest tests/
```

The regression suite checks, among other things, that the plain and
symmetry-reduced pipelines agree to machine precision and that $K_5$ carries
the known uniform edge MI $I = 0.122613$ bits.

## Building the documentation

The docs toolchain is a development dependency group (PEP 735), not a
user-facing extra:

```bash
uv sync --group docs            # or: pip install --group docs   (pip >= 25.1)
mkdocs serve      # live preview at http://127.0.0.1:8000
mkdocs build      # static site in site/
```
