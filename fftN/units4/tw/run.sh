#!/usr/bin/env bash
# combined (no BIG/SMALL split) multiplier proof and its 1/2-ulp mutation for every FFT16/FFT32 twiddle constant
cd "$(dirname "$0")"; E="${OSS_CAD_SUITE:-$HOME/tools/oss-cad-suite}/environment"; [ -f "$E" ] && source "$E"; rm -f results.txt   # tools; fresh results file
ls mul_*.sby | sed 's/.sby//' | xargs -P 4 -I{} bash -c 'rm -rf {}; timeout 7200 sby -f {}.sby > {}.out 2>&1; echo "{} $(cat {}/status 2>/dev/null || echo TIMEOUT) $(grep -o "Elapsed clock time.*" {}/logfile.txt | tail -1)" >> results.txt'   # 4 at a time
echo done >> results.txt                                                             # end marker
