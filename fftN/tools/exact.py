"""Exact-enough trigonometric constants: cos(pi*m/2^k) via half-angle formulas in 70-digit Decimal arithmetic,
returned as Fractions within 1e-60 of the true value. TRUE_TWIDDLE maps a Float32 twiddle word to the true value it stands
for (the cos/sin value nearest to it)."""
# Why this file exists: the hardware multiplies by twiddle constants stored as Float32 words (e.g. 0x3f3504f3 ~ 0.70710677).
# The exact DFT uses the TRUE value cos(pi/4) = sqrt(2)/2 = 0.7071067811865... The error bound must include the
# difference, so we need the true value to far more digits than float64 gives. (Note: the code below actually uses a
# Taylor series, not half-angle formulas as the docstring says; check_upper_z3.py independently uses half-angle roots.)
from decimal import Decimal, getcontext   # Decimal = decimal floating point with a precision we choose
from fractions import Fraction as F       # results are returned as exact Fractions of the 80-digit Decimal value
import math, struct
getcontext().prec = 80                    # every Decimal operation below is carried to 80 significant digits
def cos_pi_frac(m, den):           # cos(pi*m/den), den a power of two, exact to ~1e-70
    m %= 2 * den                          # cos has period 2*pi: reduce the angle pi*m/den into [0, 2*pi)
    if m > den: m = 2 * den - m          # cos(pi + x) symmetry handled below
    #   (this line uses cos(2*pi - a) = cos(a), so now the angle is in [0, pi])
    # reduce to [0, den/2] and track sign
    sign = 1
    if m > den // 2: m = den - m; sign = -1   # cos(pi - a) = -cos(a): angle now in [0, pi/2]
    if m == 0: return F(sign)                 # cos(0) = 1 exactly (times the sign)
    if 2 * m == den: return F(0)              # cos(pi/2) = 0 exactly
    # cos(pi*m/den) with 0 < m < den/2: half-angle recursion from cos(pi/2) = 0 upward is not direct; use series instead
    # Taylor series cos x = 1 - x^2/2! + x^4/4! - ... ; x <= pi/2 so the terms shrink fast
    x = Decimal(m) * pi() / Decimal(den); c = Decimal(1); t = Decimal(1); k = 0   # c = running sum, t = current term
    while True:
        k += 2; t = -t * x * x / (k * (k - 1)); c += t    # next term = previous * (-x^2) / (k (k-1))
        if abs(t) < Decimal(10) ** -75: break            # stop once a term is below 1e-75 (far below what we need)
    return sign * F(c)                                    # exact Fraction of the 80-digit result
def pi():
    getcontext().prec = 80
    # Machin formula
    # pi = 4 * (4 arctan(1/5) - arctan(1/239)); arctan(1/n) by its alternating series 1/n - 1/(3n^3) + 1/(5n^5) - ...
    def arctan_inv(n):
        x = Decimal(1) / n; x2 = x * x; s = x; t = x; k = 1   # s = running sum, t = x^k with sign
        while True:
            t *= -x2; k += 2; d = t / k; s += d               # next odd power, divided by its exponent
            if abs(d) < Decimal(10) ** -78: return s          # converged to ~78 digits
    return 4 * (4 * arctan_inv(5) - arctan_inv(239))
def true_twiddle(word, N):
    """the exact cos/sin value (as Fraction) that the Float32 word approximates; 0 and +-1 exact"""
    v = struct.unpack('<f', struct.pack('<I', word))[0]   # the Float32 value the hardware actually stores
    if v == 0: return F(0)                                # 0 is exact
    cands = [cos_pi_frac(m, N) for m in range(0, 2 * N)]          # cos(pi m / N) covers every cos/sin of 2 pi k / N
    # (sin a = cos(a - pi/2), and every angle 2*pi*k/N and its quarter-turn shift is a multiple of pi/N)
    best = min(cands, key=lambda c: abs(float(c) - v))    # the true constant closest to the stored word
    assert abs(float(best) - v) < 1e-6, (hex(word), v)    # a Float32 twiddle is within ~6e-8 of its true value: sanity
    return best
