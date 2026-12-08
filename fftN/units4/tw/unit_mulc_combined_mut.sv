// multfp32fp32 with the twiddle constant on port a, ONE proof for every finite data word (no BIG / SMALL split). Latency 8.
// Claim, for every finite data x:
//   result normal (exponent != 0): sign right, exponent right, 0 <= |x*t| - |out| < 1 ulp(out)       (truncation)
//   result zero (exponent 0):      x is zero/subnormal, or |x*t| < 2^-125 (= 2N, the RTL's early underflow)
// Together these give |out - x*t| < max(ulp(out), 2^-125) for every finite x. The old split proved BIG (x exponent >= 30,
// first line only) and SMALL (x exponent < 30: |out| < 2^-96, right sign or 0), and the bookkeeping covered SMALL by a
// 2^-94 allowance. Here the significand product is compared at the scale of the product, so 49-bit integers suffice.
module unit_mulc_combined_mut(input clk);
  localparam [30:0] TV = `TWV;                        // the twiddle's exponent and fraction (sign free)
  (* anyseq *) reg [31:0] a; (* anyseq *) reg ts;     // data word and twiddle sign, free on every cycle
  wire [31:0] b = {ts, TV};
  wire [31:0] o;
  multfp32fp32 u(.clk(clk), .enable(1'b1), .rst(1'b0), .a(b), .b(a), .out(o));   // twiddle on port a, as in the FFT
  reg [31:0] pa [0:7], pb [0:7]; reg [7:0] t = 0; integer i;
  always @(posedge clk) begin
    pa[0] <= a; pb[0] <= b;
    for (i = 1; i < 8; i = i + 1) begin pa[i] <= pa[i-1]; pb[i] <= pb[i-1]; end
    if (t < 255) t <= t + 1;
  end
  wire [31:0] x = pa[7], y = pb[7];
  wire [7:0] ea = x[30:23], eo = o[30:23], ec = TV[30:23];
  wire sgn = x[31] ^ y[31];
  wire [47:0] p = {1'b1, x[22:0]} * {1'b1, TV[22:0]};        // exact significand product (x normal)
  wire [9:0] base = {2'b0, ea} + {2'b0, ec} - 10'd127;       // expected biased exponent without a carry
  wire carry = {2'b0, eo} == base + 1;
  wire [48:0] ou = {25'd0, 1'b1, o[22:0]} << (carry ? 24 : 23);
  wire [48:0] ulp = carry ? (49'd1 << 24) : (49'd1 << 23);
  always @* if (t >= 8 && ea != 255) begin                   // every finite data word
    assert(eo != 255);                                       // never overflows (|t| < 1)
    if (eo != 0) begin                                       // normal result
      assert(ea != 0 && o[31] == sgn);                       // only from a normal x, with the right sign
      assert({2'b0, eo} == base || carry);                   // right exponent
      assert({1'b0, p} >= ou && {1'b0, p} - ou < (ulp >> 1));   // MUTATION: claims half an ulp; must FAIL       // truncation: 0 <= exact - out < 1 ulp(out)
    end else begin                                           // zero result
      assert(ea == 0 || {2'b0, ea} + {2'b0, ec} <= 10'd127); // x flushed, or |x t| < 2^(ea+ec-252) <= 2^-125
    end
  end
endmodule
