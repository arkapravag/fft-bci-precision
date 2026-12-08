#!/usr/bin/env bash
# run the combined (single-proof) adder and multiplier lemmas on the website RTL units, in parallel
cd "$(dirname "$0")"; E="${OSS_CAD_SUITE:-$HOME/tools/oss-cad-suite}/environment"; [ -f "$E" ] && source "$E"; rm -f results.txt
for t in add_combined add_combined_mut mul_combined mul_combined_mut; do (rm -rf $t; sby -f $t.sby > $t.out 2>&1; echo "$t $(cat $t/status 2>/dev/null || echo NONE) $(grep -o 'Elapsed clock time.*' $t/logfile.txt | tail -1)" >> results.txt) & done; wait; echo done >> results.txt
