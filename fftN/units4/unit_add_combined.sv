// addfp32 error guarantee as ONE proof for every finite operand pair (no BIG / TINY split). Latency 11.
// Claim:  |out - (a+b)| <= 2 ulp(larger) (+ 2^-7 ulp if an operand is more than K binades below and was dropped)
//                          + 2^-125 (flush-to-zero of subnormal inputs / underflowing results)
// How it stays small: like the old BIG proof, every value is an exact integer in units of 2^(EB-150-K), where EB is
// the larger operand's effective exponent (subnormal -> 1) and one ulp of the larger operand = 2^K units. The flush term
// 2^-125 is 2^(25+K-EB) units: large only when the operands are tiny, and never more than 2^54 (EB >= 1), so 64-bit
// integers still suffice. For EB > 25+K it is below one unit and is counted as 1 unit (a safe over-approximation).
// The old split proved the same thing as BIG (30 <= EB <= 253, without the flush term) plus TINY (EB < 30, in 2^-149 units).
module unit_add_combined(input clk);
  localparam K = 30;
  (* anyseq *) reg [31:0] a, b;                       // any operands on any cycle (chosen by the solver)
  wire [31:0] o;
  addfp32 u(.clk(clk), .enable(1'b1), .rst(1'b0), .a(a), .b(b), .out(o));   // the real SPIRAL adder
  reg [31:0] pa [0:10], pb [0:10]; reg [7:0] t = 0; integer i;              // operand history (pipeline depth 11)
  always @(posedge clk) begin
    pa[0] <= a; pb[0] <= b;
    for (i = 1; i < 11; i = i + 1) begin pa[i] <= pa[i-1]; pb[i] <= pb[i-1]; end
    if (t < 255) t <= t + 1;
  end
  wire [31:0] x = pa[10], y = pb[10];                 // the operands of the current output
  wire [7:0]  ex = x[30:23] == 0 ? 8'd1 : x[30:23], ey = y[30:23] == 0 ? 8'd1 : y[30:23];      // effective exponents
  wire [23:0] sx = x[30:23] == 0 ? {1'b0, x[22:0]} : {1'b1, x[22:0]}, sy = y[30:23] == 0 ? {1'b0, y[22:0]} : {1'b1, y[22:0]};
  wire [7:0]  EB = ex > ey ? ex : ey;                 // larger effective exponent
  wire [7:0]  dx = EB - ex, dy = EB - ey;             // binades below EB
  wire finite = x[30:23] != 255 && y[30:23] != 255;
  function signed [63:0] rel(input s, input [23:0] m, input [7:0] d);   // exact value in units of 2^(EB-150-K)
    reg signed [63:0] v; begin v = (d <= K) ? $signed({40'd0, m} << (K - d)) : 64'sd0; rel = s ? -v : v; end
  endfunction
  wire signed [63:0] ref = rel(x[31], sx, dx) + rel(y[31], sy, dy);    // exact a + b (operands > K binades below dropped)
  wire [7:0] eo = o[30:23];
  wire signed [8:0] sh = $signed({1'b0, eo}) - $signed({1'b0, EB}) + K;
  wire signed [63:0] ov_m = (eo == 0) ? 64'sd0 : $signed({40'd0, 1'b1, o[22:0]} << sh);   // the RTL never outputs a subnormal
  wire signed [63:0] ov = o[31] ? -ov_m : ov_m;
  wire signed [63:0] diff = ov - ref;
  wire [7:0] fl = 8'd25 + K - EB;                                      // exponent of the flush term in these units
  wire signed [63:0] flush = (EB <= 8'd25 + K) ? (64'sd1 <<< fl) : 64'sd1;
  wire signed [63:0] tol = ((64'sd`KA) <<< (K - 8)) + ((dx > K || dy > K) ? (64'sd1 <<< (K - 7)) : 64'sd0) + flush;
  always @* if (t >= 11 && finite && EB <= 253) begin
    assert(eo != 255 && eo <= EB + 1);                 // finite, exponent grows by at most one
    assert(eo == 0 || (sh >= 0 && sh <= K + 1));       // the output lies in the range the units can express exactly
    assert(diff <= tol && -diff <= tol);               // THE error rule
  end
endmodule
