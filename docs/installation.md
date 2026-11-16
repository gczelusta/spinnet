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
uv add --editable /path/to/spinnet-mi          # live-editable path dependency
uv add /path/to/spinnet-mi/dist/spinnet_mi-0.1.0-py3-none-any.whl   # frozen wheel
```

`pynauty` compiles a C extension; it needs a C compiler if no wheel matches
your platform (e.g. Linux/ARM).

## macOS notes

- The `numba>=0.61` floor in the dependencies is load-bearing: without it,
  resolvers that pick the newest numpy backtrack into ancient
  `numba 0.53` / `llvmlite 0.36`, which cannot build on any recent Python
  ("Cannot install on Python version 3.13.x; only versions >=3.6,<3.10 are
  supported"). Apple Silicon with a native (arm64) Python then installs from
  wheels throughout.
- **Intel Macs** (or an x86_64 Python under Rosetta — check with
  `python -c "import platform; print(platform.machine())"`): numba/llvmlite
  stopped shipping Intel macOS wheels after llvmlite 0.45 / numba 0.62.
  Constrain `llvmlite<0.46` (e.g. `uv add "llvmlite<0.46"` or a pip
  constraints file); the resolver then selects
  `llvmlite 0.45.x + numba 0.62.x + numpy 2.3.x`, all available as Intel
  wheels for Python up to 3.13. Alternatively use conda-forge, which still
  builds numba for Intel macOS.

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
