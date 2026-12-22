#!/bin/bash
set -e
here="$(cd "$(dirname "$0")" && pwd)"
cocoa="$here/../../../../../Cocoa"
source ~/miniconda/etc/profile.d/conda.sh
conda activate cocoa
cd "$cocoa"
set -eu
export FORTRAN_COMPILER="$(command -v gfortran)"
for version in tight stock; do
  dir="$here/cache/$version"
  mkdir -p "$dir"
  cp -Rp external_modules/code/CAMB/{fortran,forutils,camb,setup.py,pyproject.toml,README.rst} "$dir/"
  (
    cd "$dir"
    python - "$version" <<'PY'
from pathlib import Path
import sys
p=Path("fortran/halofit.f90")
s=p.read_text()
if sys.argv[1]=="tight":
    assert s.count("diff).le.0.001")==1
    for op in ["diff).le.", "diff.gt.", "diff.lt.-"]:
        assert s.count(op+"0.001")==1
        s=s.replace(op+"0.001",op+"1.e-7_dl")
p.write_text(s)
PY
    export RECOMBINATION_FILES="recfast cosmorec" ROOTDIR="$cocoa"
    make -C fortran python
    test camb/camblib.so -nt fortran/halofit.f90
    python -c 'import camb;print(camb.__file__)'
  )
done
