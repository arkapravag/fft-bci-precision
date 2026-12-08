#!/usr/bin/env bash
# reproduce.sh : one entry point for every result in the report.
#   ./reproduce.sh quick      build Daisy, re-prove all reported designs, redraw the figures      (~20 min, no recordings)
#   ./reproduce.sh all        the full pipeline from the simulated recordings to the figures    (~1 day on 8 cores)
#   ./reproduce.sh <stage>    one stage: setup check figs report data range programs sweep band tol search simcheck cores proofs
# Environment: PYTHON (default python3), JOBS (parallel Daisy processes, default: number of cores),
#              RULES (rules searched in the 'search' stage, default "rne trunc spiral"), NO_PIP=1 (skip pip install).
set -euo pipefail
cd "$(dirname "$0")"; ROOT=$PWD                                    # every path below is relative to the repository
PY=${PYTHON:-python3}; JOBS=${JOBS:-$(nproc)}; RULES=${RULES:-"rne trunc spiral"}
DAISY_URL=https://github.com/malyzajko/daisy.git                  # upstream Daisy
DAISY_COMMIT=6a6f47abdd231d3009444e9e1b8ce9febc28c27e             # the commit the patch applies to
DAISY_DIR=$ROOT/daisy/daisy-spiral-fp32                           # where the patched Daisy is built (precision/daisy_oracle.py)
SIZES="8 16 32"                                                   # FFT sizes
say() { printf '\n== %s\n' "$*"; }                                # stage banner

setup() {                                                         # Python packages and the patched Daisy
  say "setup: Python packages"
  [ -n "${NO_PIP:-}" ] || $PY -m pip install -r requirements.txt
  say "setup: Daisy at $DAISY_COMMIT + daisy/daisy_fft.patch"
  if [ ! -d "$DAISY_DIR/.git" ]; then
    git clone "$DAISY_URL" "$DAISY_DIR"
    git -C "$DAISY_DIR" checkout -q "$DAISY_COMMIT"
    git -C "$DAISY_DIR" apply "$ROOT/daisy/daisy_fft.patch"      # per-unit formats, rounding rules, AllocRunner, ...
  fi
  (cd "$DAISY_DIR" && sbt -batch compile script)                 # compiles and writes the 'daisy' launcher with the classpath
}

check() {                                                         # re-prove every reported design (minutes)
  say "check: Daisy bounds of every reported design vs its tolerance"
  $PY precision/k1/verify_designs.py
}

figs() {                                                          # figures of the report from the result files
  say "figs: paper/figs/*.pdf"
  $PY paper/make_figs.py
}

report() {                                                        # the PDF (needs a LaTeX installation)
  say "report: paper/report.pdf"
  (cd paper && latexmk -pdf -interaction=nonstopmode report.tex)
}

data() {                                                          # 768 MEArec recordings, 8 s, 32 channels, 32 kHz (~28 GB)
  say "data: precision/raw/raw_<i>.h5 (MEArec 1.11, templates in data/templates.h5)"
  $PY precision/gen_raw.py 768 8
}

range() {                                                         # 1 kHz input range (report: Input Range)
  say "range: precision/k1/ds_range.json"
  $PY precision/k1/ds_range.py
}

programs() {                                                      # Daisy programs from the traced operation graphs
  say "programs: precision/daisy/SpiralFFT<N>_*k1.scala (already in the repository; regenerated here)"
  for N in $SIZES; do
    K=$([ $N = 8 ] && echo 2 || ([ $N = 16 ] && echo 3 || echo 5)); C="X[0].re"   # kept bins X[0..K-1]
    for ((b = 1; b < K; b++)); do C="$C,X[$b].re,X[$b].im"; done
    BOX_LO=-215.5 BOX_HI=181.0 GEN_SUFFIX=k1 GEN_N=$N BAND_COMPS="$C" $PY precision/gen_daisy.py
  done
}

sweep() {                                                         # Step 1: uniform fraction width, m = 4 .. 52, three rules
  for N in $SIZES; do say "sweep: FFT$N -> precision/k1/sweep_$N.json"; $PY precision/k1/k1_sweep.py $N; done
}

band() {                                                          # Step 3: units that cannot reach a kept output
  for N in $SIZES; do say "band: FFT$N -> precision/k1/final_$N.json"; $PY precision/k1/k1_final.py $N; done
}

tol() {                                                           # tolerances, Step 1 widths, Step 2 exponent, band-only cost
  for V in strict practical; do for N in $SIZES; do
    say "tol: FFT$N $V -> precision/k1/tol_${V}_$N.json"; $PY precision/k1/k1_tol.py $N $V
  done; done
}

search() {                                                        # Step 4: greedy descent, annealing, systematic split
  for V in strict practical; do for R in $RULES; do for N in $SIZES; do
    STEPS=$([ $N = 8 ] && echo 3000 || ([ $N = 16 ] && echo 1500 || echo 400))   # annealing steps per chain
    TOL=$($PY -c "import json; print(json.load(open('precision/k1/tol_${V}_$N.json'))['tol'])")
    say "search: FFT$N $R $V (tolerance $TOL uV) -> precision/k1/ann_${N}_${R}_${V}.json"
    (cd precision && ANN_SET=k1 ANN_VARIANT=$V ANN_TOL=$TOL ANN_POOL=$JOBS ANN_N=$N ANN_MODE=$R \
       $PY ds75/ann_search.py 8 $STEPS)
  done; done; done
}

simcheck() {                                                      # bit-accurate simulation of the final designs
  say "simcheck: precision/k1/simcheck_tol.json"
  $PY precision/k1/simcheck_tol.py 200000
}

cores() {                                                         # SPIRAL Verilog (generated by you, see fftN/README.md)
  for N in $SIZES; do
    [ -f spiral/dft$N.v ] || { echo "missing spiral/dft$N.v: generate it as described in fftN/README.md"; exit 1; }
    say "cores: FFT$N -> fftN/n$N/dut.v, re-traced graph compared with fftN/n$N/graph.json"
    cp fftN/n$N/graph.json fftN/n$N/graph.committed.json           # keep the committed graph
    $PY fftN/tools/setup.py $N spiral/dft$N.v fftN/n$N               # testbench and timing (Icarus Verilog)
    (cd fftN/tools && $PY graph.py ../n$N)                           # trace the operation graph again
    $PY -c "import json,sys; a,b=(json.load(open(f'fftN/n$N/{f}.json'))['graph'] for f in ('graph','graph.committed')); sys.exit(0 if a==b else 'graph differs')"
    mv fftN/n$N/graph.committed.json fftN/n$N/graph.json; echo "FFT$N graph identical"
  done
  $PY fftN/tools/extract_units.py fftN/n8/dut.v fftN/units4/fpunits.v   # the units for the proofs
  cp fftN/units4/fpunits.v fftN/units4/tw/fpunits.v
}

proofs() {                                                        # SymbiYosys proofs of the SPIRAL unit rules (OSS CAD Suite)
  say "proofs: fftN/units4/results.txt and fftN/units4/tw/results.txt"
  [ -f fftN/units4/fpunits.v ] || { echo "run ./reproduce.sh cores first (needs the SPIRAL Verilog)"; exit 1; }
  bash fftN/units4/run.sh; bash fftN/units4/tw/run.sh
  cat fftN/units4/results.txt fftN/units4/tw/results.txt
}

quick() { setup; check; figs; }
all() { setup; data; range; sweep; band; tol; search; simcheck; figs; check; }

[ $# -ge 1 ] || { sed -n '2,6p' "$0"; exit 1; }                  # no argument: print the usage lines above
for stage in "$@"; do "$stage"; done
