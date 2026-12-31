#!/usr/bin/env bash
# Compile GALAXY 16 and run the comparison cases with it (about 3 minutes).
#   ./run_galaxy.sh galaxy.tar [work directory]
# Needs gfortran, gcc and make. PGPLOT is not needed. The original sources are
# unpacked and compiled as they are.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
archive=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
work=${2:-$here/work}
mkdir -p "$work"; cd "$work"; work=$PWD

if [ ! -x bin/galaxy ]; then
  tar xf "$archive"
  # gfortran 16 refuses two of the original files without -std=legacy: every
  # gfortran call below, those of GALAXY's own scripts included, goes through this
  mkdir -p tools
  printf '#!/bin/sh\nexec "%s" -std=legacy "$@"\n' "$(command -v gfortran)" > tools/gfortran
  chmod +x tools/gfortran
  export PATH="$work/tools:$PATH"
  mkdir -p GALAXY16/lib bin
  for part in lib16 utils RAJ; do (cd GALAXY16/SRC/$part; sh ./rebuild) > build_$part.log 2>&1; done
  cd GALAXY16/SRC/progs
  make inc aarrays.o blkdat.o > "$work/build_progs.log" 2>&1
  library="../../lib/main16.a ../../lib/RAJ.a ../../lib/libutils.a"
  for program in cold smooth mkpcs pcs2dmp dmp2pcs galaxy; do
    gfortran -w -fallow-argument-mismatch -c $program.f
    gfortran $program.o blkdat.o $library "$here/no_pgplot.f" -o "$work/bin/$program"
  done
  cd "$work"
fi
export PATH="$work/bin:$PATH"
ln -sfn GALAXY16/EXAMPLES/Basis Basis

evolve() { echo 0 | pcs2dmp 100 > start.log 2>&1; echo 0 | galaxy 100 > galaxy.log 2>&1; }

if [ ! -f cold/run100.pcs60 ]; then
  mkdir -p cold; cd cold; cp "$here/cases/cold.dat" run100.dat
  printf '0\n1\ny\nsoft\n0.367879\n1\n1\n8\nkaln\n999\n0\n6\n5000\ny\n0\n' | cold > make.log 2>&1
  mv kaln5k.dfn run100.dfn
  mkpcs 100 < /dev/null >> make.log 2>&1
  evolve
  for t in 40 60; do echo $t | dmp2pcs 100 >> make.log 2>&1; done
  cd ..
fi

if [ ! -f isochrone_start/run100.pcs0 ]; then
  mkdir -p isochrone_start; cd isochrone_start; cp "$here/cases/isochrone_start.dat" run100.dat
  printf 'y\n160 25 10\n0\ny\n' | smooth 100 > make.log 2>&1
  mv kaln40k.dfn run100.dfn
  mkpcs 100 < /dev/null >> make.log 2>&1
  cd ..
fi

for softening in 0.05 0.1 0.2; do (
  mkdir -p isochrone_$softening; cd isochrone_$softening
  [ -f run100.pcs0 ] && exit 0
  cp ../isochrone_start/run100.dfn .
  sed "s/@SOFTENING@/$(python3 -c "print(20 * $softening)")/" "$here/cases/isochrone.dat" > run100.dat
  cp ../isochrone_start/run100.pcs0 .
  evolve
) & done
wait

# 3D cases, if their starts were written by: python compare3d.py prepare
for case in sphere hybrid; do (
  [ -f $case/run100.pcs0 ] && [ ! -f $case/run100.pcs10 ] || exit 0
  cd $case; evolve; echo 10 | dmp2pcs 100 > dmp2pcs.log 2>&1
) & done
wait
echo "GALAXY runs are in $work; now: python $here/compare.py $work"
