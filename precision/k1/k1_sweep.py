"""b4_sweep.py (E64): 1 kHz setup (fs = 1 kHz for every size; outputs = the bins covering 0-140 Hz: FFT8 X[0..1], FFT16 X[0..2], FFT32 X[0..4], input range [-215.5, 181.0] uV: 1 kHz data seen, +-10 uV),
uniform width sweep m = 4 .. 52, every unit and twiddle ROM at m fraction bits, all through AllocRunner:
  rne / trunc : FloatBits<m><mode> (unbounded exponent), inputs FloatBits23rne (as E55 / E59)
  spiral      : FloatBits<m>e8spiral (E61 per-unit SPIRAL rule, one width everywhere, Float32 exponent), inputs FloatBits23e8rne
Bound vs the true DFT: Daisy's + N log2(N) 215.5 2^-52 (the oracle's 337 uV literal term replaced).
Usage: python3 k1/k1_sweep.py N  ->  precision/b4/sweep_<N>.json"""
import sys, json, math                                                   # standard library
P = __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))); sys.path.insert(0, P)   # precision/ (the folder above this script)
from daisy_oracle import Oracle
N = int(sys.argv[1]); TW = N * int(math.log2(N)) * 215.5 * 2.0 ** -52; OUT = {}
for mode in ('rne', 'trunc', 'spiral'):
    class U(Oracle):
        """cfg = m: every unit / twiddle at m fraction bits"""
        def bits_of(self, m, v):
            k, l = self.kind[v]
            if k == 'input': return 'FloatBits23e8rne' if mode == 'spiral' else 'FloatBits23rne'
            if k == 'twiddle': return f'FloatBits{m}e8rne' if mode == 'spiral' else f'FloatBits{m}rne'
            return f'FloatBits{m}e8spiral' if mode == 'spiral' else f'FloatBits{m}{mode}'
        def key(self, m): return m
    o = U(N, 'rne' if mode == 'spiral' else mode, 'alloutk1'); fix = float(o.tw_term) - TW; OUT[mode] = {}
    for m in range(4, 53):
        try: b, _ = o.eval(m); OUT[mode][m] = {f: b[f] - fix for f in o.band}
        except RuntimeError: OUT[mode][m] = 'refused'
    o.close()
    need = min(m for m, r in OUT[mode].items() if isinstance(r, dict) and max(r.values()) <= 0.1)
    print(N, mode, 'fewest m for 0.1 uV:', need, ' worst output there:', max(OUT[mode][need], key=OUT[mode][need].get), flush=True)
OUT['need'] = {md: min(m for m, r in OUT[md].items() if isinstance(r, dict) and max(r.values()) <= 0.1) for md in ('rne', 'trunc', 'spiral')}
json.dump(OUT, open(f'{P}/k1/sweep_{N}.json', 'w'), indent=1)
