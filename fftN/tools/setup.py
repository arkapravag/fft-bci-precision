"""setup.py N RTL OUTDIR : copy the core, write a multi-frame Icarus testbench for an N-point SPIRAL streaming FFT
(4 lanes = 2 complex words per cycle, N/2 input beats), compile it, and record the timing in timing.json.
Frame protocol (same as the FFT8 harness): reset for cycles 0-2, 'next' at cycle 6, input beats at cycles 7 .. 6+N/2,
outputs on the N/2 cycles after next_out."""
import sys, re, json, subprocess, os
N, RTL, OUT = int(sys.argv[1]), sys.argv[2], sys.argv[3]; B = N // 2
os.makedirs(OUT, exist_ok=True)
src = open(RTL).read()
lat = int(re.search(r'Latency:\s*(\d+)', src).group(1))
open(f'{OUT}/dut.v', 'w').write(src[src.index('module dft_top('):])
NO = 6 + lat                         # cycle at which next_out is high
FR = NO + B + 4                      # cycles per frame in the multi-frame testbench
tb = f'''// multi-frame testbench for the N={N} core: frame f uses words w[{2*N}f .. {2*N}f+{2*N-1}] (r0 i0 r1 i1 ...); full reset per frame
module tb;
  reg clk = 0; always #5 clk = ~clk;
  reg [31:0] w [0:{2*N}*20000-1]; reg [15:0] cycle = 0; integer f = 0, nfr, k;
  wire reset = cycle < 3; wire nxt = cycle == 6; wire next_out;
  wire [31:0] Y0, Y1, Y2, Y3;
  wire inb = cycle >= 7 && cycle < 7 + {B};
  wire [15:0] b = cycle - 7;
  wire [31:0] X0 = inb ? w[{2*N}*f + 4*b + 0] : 0, X1 = inb ? w[{2*N}*f + 4*b + 1] : 0,
              X2 = inb ? w[{2*N}*f + 4*b + 2] : 0, X3 = inb ? w[{2*N}*f + 4*b + 3] : 0;
  dft_top dut(.clk(clk), .reset(reset), .next(nxt), .next_out(next_out),
    .X0(X0), .X1(X1), .X2(X2), .X3(X3), .Y0(Y0), .Y1(Y1), .Y2(Y2), .Y3(Y3));
  reg [1023:0] fn; reg dump = 0;
  initial begin
    if (!$value$plusargs("HEX=%s", fn) || !$value$plusargs("N=%d", nfr)) $finish;
    $readmemh(fn, w);
    if ($test$plusargs("VCD")) begin $dumpfile("w.vcd"); $dumpvars(0, tb); end
  end
  always @(posedge clk) begin
    if (cycle == {NO} && !next_out) $display("TIMING next_out not high at cycle {NO}");
    if (cycle > {NO} && cycle <= {NO} + {B}) $display("OUT %0d %h %h %h %h", f, Y0, Y1, Y2, Y3);
    if (cycle == {FR}) begin cycle <= 0; f <= f + 1; if (f + 1 == nfr) $finish; end
    else cycle <= cycle + 1;
  end
endmodule
'''
open(f'{OUT}/tb.v', 'w').write(tb)
env = os.environ.copy()
r = subprocess.run(['iverilog', '-g2012', '-o', f'{OUT}/simm', f'{OUT}/tb.v', f'{OUT}/dut.v'], capture_output=True, text=True)
print(r.stdout[-500:], r.stderr[-500:])
json.dump({'N': N, 'beats': B, 'latency': lat, 'next_out_cycle': NO, 'first_output_cycle': NO + 1, 'frame_cycles': FR + 1, 'rtl': RTL}, open(f'{OUT}/timing.json', 'w'), indent=1)
print(json.load(open(f'{OUT}/timing.json')))
