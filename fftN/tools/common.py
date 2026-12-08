"""Shared helpers for the N-point toolkit."""
# struct: pack/unpack raw bytes (used to move between a Python float and its 32-bit Float32 bit pattern)
# math: cos/sin/pi for the float64 DFT coefficients; random/json/os/re/subprocess: re-exported to the tools that do `from common import *`
import struct, math, random, json, os, re, subprocess
# Fraction = exact rational numbers (no rounding at all); the error-bound tools use them for exact arithmetic
from fractions import Fraction as F
# f2w: Python float -> the 32-bit word the hardware sees. pack('<f') rounds the float to Float32 (little-endian 4 bytes),
#      unpack('<I') reads those same 4 bytes back as an unsigned integer = the IEEE-754 bit pattern.
f2w = lambda v: struct.unpack('<I', struct.pack('<f', v))[0]
# w2f: the reverse: 32-bit word -> the Float32 value it encodes (returned as a Python float, which holds it exactly)
w2f = lambda w: struct.unpack('<f', struct.pack('<I', w))[0]
# names(N): the 2N output names in the order the hardware emits them: X[0].re, X[0].im, X[1].re, X[1].im, ...
def names(N): return [f'X[{k}].{c}' for k in range(N) for c in ('re', 'im')]
# coefs(N, k, comp): the DFT row for one output as 2N float64 numbers, one per input word (r0 i0 r1 i1 ...).
#   X[k] = sum_n x[n] * e^(-2*pi*i*k*n/N); with x[n] = r + i*im and e^(iw) = cos w + i sin w:
#   Re X[k] = sum_n ( r*cos w - im*sin w ),  Im X[k] = sum_n ( r*sin w + im*cos w ),  w = -2*pi*k*n/N
def coefs(N, k, comp):               # DFT coefficients (float64) for output k, component comp, over r0 i0 r1 i1 ...
    co = []                                              # will hold 2N coefficients
    for n in range(N):                                   # one complex input sample at a time
        w = -2 * math.pi * k * n / N; cs, sn = math.cos(w), math.sin(w)   # the twiddle angle and its cos/sin
        co += ([cs, -sn] if comp == 're' else [sn, cs])  # coefficient of r_n and of im_n (formulas above)
    return [0.0 if abs(v) < 1e-12 else v for v in co]    # clean float noise: cos(pi/2) = 6e-17 becomes an exact 0
# parse_name('X[3].im') -> (3, 'im')
def parse_name(n): m = re.match(r'X\[(\d+)\]\.(re|im)', n); return int(m.group(1)), m.group(2)
# write_hex: write frames (lists of 32-bit words) to a $readmemh file, one 8-hex-digit word per line, frames back to back
def write_hex(path, frames): open(path, 'w').write('\n'.join(f'{w:08x}' for fr in frames for w in fr) + '\n')
# run_icarus(d, hexf, nfr): run the compiled Icarus testbench DIR/simm (from setup.py) on nfr frames read from hexf.
#   The testbench resets the core, feeds each frame alone, and prints "OUT <frame> <hex words...>" for every output beat.
#   Returns {frame index: [all 2N output words of that frame, in names() order]}.
def run_icarus(d, hexf, nfr, vcd=False):
    # vvp = the Icarus simulator runtime; -n = exit at $finish instead of an interactive prompt;
    # +HEX / +N are plusargs read by the testbench ($value$plusargs); +VCD makes it dump every signal to w.vcd
    d = os.path.abspath(d); args = ['vvp', '-n', f'{d}/simm', f'+HEX={hexf}', f'+N={nfr}'] + (['+VCD'] if vcd else [])
    out = subprocess.run(args, capture_output=True, text=True, cwd=d).stdout   # run it in DIR and capture what it prints
    outs = {}
    for line in out.splitlines():
        if line.startswith('OUT'):
            # "OUT f y0 y1 y2 y3": frame number and the 4 words of one output beat; append them to that frame's list
            _, f, *ys = line.split(); outs.setdefault(int(f), []).extend(int(y, 16) for y in ys)
        # the testbench prints TIMING if next_out did not arrive exactly `latency` cycles after next: stop loudly
        if line.startswith('TIMING'): raise RuntimeError(line)
    return outs
