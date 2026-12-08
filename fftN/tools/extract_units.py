"""extract_units.py SRC OUT : copy SPIRAL's floating-point unit modules (addfp32, subfp32, multfp32fp32 and the
multfxp24fxp24 it uses) out of a generated core into OUT, for the unit proofs in fftN/units4 (the RTL itself is not
redistributed; see fftN/README.md)."""
import sys                                                               # standard library
src = open(sys.argv[1]).read(); out = ''                                 # the generated Verilog
for m in ('addfp32', 'subfp32', 'multfp32fp32', 'multfxp24fxp24'):      # the units the FFT instantiates
    i = src.index(f'module {m}(')                                        # start of the module
    out += src[i:src.index('endmodule', i) + 9] + '\n'                   # up to and including its endmodule
open(sys.argv[2], 'w').write(out)                                        # one file with the four modules
