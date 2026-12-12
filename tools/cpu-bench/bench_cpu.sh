#!/usr/bin/env bash
# CPU scaling baseline for coupledSimpleFoam (FoamWin roadmap Phase 4.1).
#
# Runs the public benchmark cases of tools/gpu-bench on the CPU at several MPI rank counts, each
# against its segregated OpenFOAM reference, and appends one row per run to results.csv:
#   cavity  lid-driven cube, n^3 cells, isothermal:  coupledSimpleFoam vs foamRun (incompressibleFluid)
#   duct    heated square duct, n x n x 8n cells:    coupledSimpleFoam solveEnergy vs foamRun (fluid)
#   cht     the duct inside a solid shell:           coupledSimpleFoam conjugate vs foamMultiRun
#
# usage: bench_cpu.sh <results dir> [rank counts, default "1 4 8"] [cavity n=80] [duct n=40] [cht n=32]
# env:   BENCH_ROOT  where the cases are made (default ~/cpu-bench)
#        SOLVER_BIN  directory holding the coupledSimpleFoam to test (default: the one on PATH)
#        ONLY        run only these kinds, e.g. "cavity duct"
#        OMP_NUM_THREADS  threads per rank (default 1)
#        SKIP_CONJUGATE   set to skip coupledSimpleFoam's conjugate runs
#        CONJ_SOLVER      its conjugateSolver (default PETSc; Eigen or AmgX)
#        MPI_LAUNCH       the launcher, followed by the rank count (default "mpirun --bind-to core -np";
#                         on SLURM "srun --cpu-bind=cores -n")
#
# The coupled runs use the tuned PETSc configuration of doc/BENCHMARKS.md 9.2 (tools/gpu-bench
# writes it) with `timing yes`. Each row records the wall time, outer iterations, whether
# residualControl was met, the seconds per outer iteration and, for the coupled solver, the mean
# seconds per outer iteration of each timed section. The conjugate mode is serial only, so it runs
# at one rank (a parallel attempt is recorded once, in notes.txt).
set -uo pipefail
out=$(mkdir -p "$1" && cd "$1" && pwd); shift
nps=${1:-"1 4 8"}; nc=${2:-80}; nd=${3:-40}; nh=${4:-32}
W="$(cd "$(dirname "$0")/../gpu-bench" && pwd)"
export BENCH_ROOT=${BENCH_ROOT:-$HOME/cpu-bench}
export USER="${USER:-$(id -un)}"
set +u; source /opt/openfoam14/etc/bashrc >/dev/null 2>&1; set -u
[ -n "${SOLVER_BIN:-}" ] && export PATH="$SOLVER_BIN:$PATH"
# one thread per MPI rank unless asked otherwise (coupledSimpleFoam's assembly is OpenMP-threaded)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
csv="$out/results.csv"
[ -f "$csv" ] || echo "case,cells,solver,np,wall_s,outer,converged,s_per_outer,sections" > "$csv"
{ echo "host: $(nproc --all) cores, $(lscpu | sed -n 's/^Model name: *//p')"
  echo "load before: $(cut -d' ' -f1-3 /proc/loadavg)"
  echo "coupledSimpleFoam: $(command -v coupledSimpleFoam), OMP_NUM_THREADS=$OMP_NUM_THREADS"
  echo "date: $(date -Is)"; } >> "$out/environment.txt"

cells() { checkMesh -case "$1" ${2:+-region $2} 2>/dev/null | awk '/^ *cells:/{print $2; exit}'; }

# run <case dir> <np> <app...> ; decomposes for np > 1; sets WALL and RC
run() {
  local d=$1 np=$2; shift 2
  local regions; regions=$(cd "$d/constant" && for r in *; do [ -d "$r/polyMesh" ] && echo "$r"; done)
  ( cd "$d" || exit 1
    rm -rf processor* [1-9]* 2>/dev/null
    if [ "$np" -gt 1 ]; then
      printf 'FoamFile { format ascii; class dictionary; object decomposeParDict; }\nnumberOfSubdomains %s;\nmethod scotch;\n' "$np" > system/decomposeParDict
      if [ -n "$regions" ]; then
        for r in $regions; do decomposePar -region "$r" >> log.decomposePar 2>&1 || { echo "0 3" > wall.txt; exit 0; }; done
      else
        decomposePar -force > log.decomposePar 2>&1 || { echo "0 3" > wall.txt; exit 0; }
      fi
      s=$(date +%s.%N); ${MPI_LAUNCH:-mpirun --bind-to core -np} "$np" "$@" -parallel > log.run 2>&1; rc=$?; e=$(date +%s.%N)
    else
      s=$(date +%s.%N); "$@" > log.run 2>&1; rc=$?; e=$(date +%s.%N)
    fi
    python3 -c "print(f'{$e-$s:.1f} $rc')" > wall.txt )
  read -r WALL RC < "$d/wall.txt"
}

# row <case> <cells> <solver> <np> <dir>
row() {
  local log=$5/log.run outer conv spo sec
  outer=$(grep -cE '^\s*Time = ' "$log")
  conv=$(grep -qE 'converged in [0-9]+ (iterations|steps)' "$log" && echo yes || echo no)
  [ "$RC" != 0 ] && conv="rc=$RC"
  spo=$(python3 -c "print(f'{$WALL/max($outer,1):.3f}')")
  sec=$(grep '^timing:' "$log" | python3 -c "
import sys
acc = {}; n = 0
for line in sys.stdin:
    t = line.split()[1:]; n += 1
    for k, v in zip(t[0::2], t[1::2]): acc[k] = acc.get(k, 0) + float(v)
print(' '.join(f'{k}={v/max(n,1):.3f}' for k, v in acc.items()))")
  echo "$1,$2,$3,$4,$WALL,$outer,$conv,$spo,$sec" | tee -a "$csv"
}

# add `timing yes` after nOuterIterations (which only the COUPLED dictionary has)
timing() { sed -i 's/^\(\s*nOuterIterations.*\)$/\1\n    timing              yes;/' "$1"; }

# done <case> <solver> <np>: the row is already in results.csv (a resumed run skips it)
done_() { grep -q "^$1,[^,]*,$2,$3," "$csv"; }

want() { [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $1 "* ]]; }

if want cavity; then
  NOUTER=200 bash "$W/gpu_bench_cases.sh" mkcase cav cavity "$nc" no cpu 1 >/dev/null
  d=$BENCH_ROOT/cav; ( cd "$d" && blockMesh > log.blockMesh 2>&1 ); n=$(cells "$d"); timing "$d/system/fvSolution"
  rm -rf "$d.seg"; cp -r "$d" "$d.seg"
  # the segregated reference runs until residualControl, not to the coupled outer limit
  sed -i -E 's/(^|; *)endTime +[0-9]+;/\1endTime 5000;/' "$d.seg/system/controlDict"
  for np in $nps; do
    done_ cavity coupled "$np" || { run "$d" "$np" coupledSimpleFoam; row cavity "$n" coupled "$np" "$d"; }
    done_ cavity foamRun "$np" || { run "$d.seg" "$np" foamRun; row cavity "$n" foamRun "$np" "$d.seg"; }
  done
fi

if want duct; then
  NOUTER=200 bash "$W/gpu_bench_cases.sh" mkcase duct duct "$nd" yes cpu 1 >/dev/null
  d=$BENCH_ROOT/duct; ( cd "$d" && blockMesh > log.blockMesh 2>&1 ); n=$(cells "$d"); timing "$d/system/fvSolution"
  python3 "$W/heated_fluid_case.py" "$d" "$d.seg" 1 >/dev/null
  for np in $nps; do
    done_ duct-energy coupled "$np" || { run "$d" "$np" coupledSimpleFoam; row duct-energy "$n" coupled "$np" "$d"; }
    done_ duct-energy foamRun-fluid "$np" || { run "$d.seg" "$np" foamRun; row duct-energy "$n" foamRun-fluid "$np" "$d.seg"; }
  done
fi

if want cht; then
  base=$BENCH_ROOT/cht
  rm -rf "$base"; python3 "$W/cht_case.py" "$base" "$nh" >/dev/null
  ( cd "$base" && blockMesh > log.blockMesh 2>&1 && splitMeshRegions -cellZones "(fluid solid)" -noFields > log.split 2>&1 )
  n="$(cells "$base" fluid)+$(cells "$base" solid)"
  python3 "$W/cht_to_coupled.py" "$base" "$base.cpl" PETSc "${CONJ_SOLVER:-PETSc}" 200 >/dev/null
  timing "$base.cpl/system/fluid/fvSolution"
  for np in $nps; do
    # the conjugate mode runs under -parallel with conjugateSolver PETSc
    if [ -z "${SKIP_CONJUGATE:-}" ]; then
      done_ cht coupled-conjugate "$np" || { run "$base.cpl" "$np" coupledSimpleFoam -region fluid; row cht "$n" coupled-conjugate "$np" "$base.cpl"; }
    fi
    done_ cht foamMultiRun "$np" || { run "$base" "$np" foamMultiRun; row cht "$n" foamMultiRun "$np" "$base"; }
  done
fi
echo "load after: $(cut -d' ' -f1-3 /proc/loadavg)" >> "$out/environment.txt"
