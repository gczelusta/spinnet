#!/usr/bin/env bash
# Build the program archive uploaded at the "Attach Files" step of the CPC
# submission: source, README, LICENSE, user manual sources, tests, test run
# (input + reference output), benchmarks and examples. Build artefacts,
# virtual environments and the rendered docs site are excluded.
set -euo pipefail
cd "$(dirname "$0")"
version=$(python3 -c "import re;print(re.search(r'^version = \"(.+)\"', open('pyproject.toml').read(), re.M).group(1))")
name="spinnet-mi-${version}"
out="${1:-..}/${name}.tar.gz"
tar --exclude='__pycache__' --exclude='*.pyc' --exclude='.venv' \
    --exclude='site' --exclude='dist' --exclude='*.egg-info' \
    --exclude='.DS_Store' --exclude='spin_network_compiler.py' \
    --exclude='BlockDefinitions.py' --exclude='benchmarks/results/*.log' \
    --transform "s,^\.,${name}," \
    -czf "${out}" \
    ./README.md ./LICENSE ./CITATION.cff ./pyproject.toml ./uv.lock \
    ./mkdocs.yml ./docs ./src ./tests ./testrun ./benchmarks ./examples \
    ./make_submission_archive.sh
echo "wrote ${out}"
echo "$(tar -tzf "${out}" | wc -l) entries"
