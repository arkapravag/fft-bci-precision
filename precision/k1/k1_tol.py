"""k1_tol.py (E65): per-FFT error tolerances for the 1 kHz setup (bins covering 0-140 Hz, input range [-215.5, 181.0] uV).
Tolerance on every kept output, from the recording chain's noise referred to X[k] (sigma * sqrt(N/2)):
  strict    : the ADC's own rounding noise, 0.195 uV step -> 0.0563 uVrms per sample -> 0.0563 sqrt(N/2)
  practical : 10 % of a 2.4 uVrms amplifier noise (Intan RHD2000 typical)      -> 0.24 sqrt(N/2)
1 fraction bits: each rule's fewest uniform m with the bound <= TOL (from sweep_<N>.json, tolerance-free data);
2 exponent: e = 8 .. 3 at that m, the smallest e whose bound is <= TOL (Daisy refuses overflow);
3 the band-only core (k1_final.py's removal set) at that m and e: bits and a Daisy check.
Usage: python3 k1/k1_tol.py N VARIANT  ->  precision/k1/tol_<variant>_<N>.json"""
import sys, json, math, re                                               # standard library
P = __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))); sys.path.insert(0, P)   # precision/ (the folder above this script)
from daisy_oracle import Oracle
N, VAR = int(sys.argv[1]), sys.argv[2]; n = str(N)
SIG = {'strict': 0.195 / math.sqrt(12), 'practical': 0.1 * 2.4}[VAR]    # per-sample rms allowed, uV
TOL = SIG * math.sqrt(N / 2)                                             # referred to X[k].re / .im
TW = N * int(math.log2(N)) * 215.5 * 2.0 ** -52
SW = json.load(open(f'{P}/k1/sweep_{n}.json')); FIN0 = json.load(open(f'{P}/k1/final_{n}.json'))
A = json.load(open(f'{P}/best/best_{n}_rne_full_obs.json')); units, tunits, words = A['units'], A['tunits'], A['words']
gs = set(FIN0['removed_units']); nw = FIN0['words']; gw = FIN0['removed_words']
def oracle(mode, m, removed=False):
    """every unit / ROM at m fraction bits and exponent cfg; removed units FloatBits2 (band-only stand-in)"""
    class U(Oracle):
        def bits_of(self, e, v):
            k, l = self.kind[v]
            if k == 'input': return 'FloatBits23rne'
            u = re.match(r'[vw]_(\w+?)_\d+$', v).group(1); mm = 2 if (removed and u in gs) else m
            return f'FloatBits{mm}e{e}rne' if k == 'twiddle' else f'FloatBits{mm}e{e}{mode}'
        def key(self, e): return e
    o = U(N, 'rne' if mode == 'spiral' else mode, 'alloutk1'); o.fix = float(o.tw_term) - TW; return o
OUT = {'variant': VAR, 'tol': TOL, 'sigma_per_sample': SIG, 'words': nw, 'removed_words': gw, 'removed_units': sorted(gs),
       'float64': 64 * nw, 'float32': 32 * nw, 'rules': {}}
for mode in ('rne', 'trunc', 'spiral'):
    m = min(int(mm) for mm, r in SW[mode].items() if isinstance(r, dict) and max(r.values()) <= TOL)   # 1 fraction bits
    o = oracle(mode, m); ex = {}
    for e in range(8, 2, -1):                                            # 2 exponent
        try: b, _ = o.eval(e); ex[str(e)] = max(b[f] - o.fix for f in o.band)
        except RuntimeError: ex[str(e)] = 'overflow'
    o.close()
    e = min(int(k) for k, v in ex.items() if v != 'overflow' and v <= TOL)
    ob = oracle(mode, m, removed=True)                                   # 3 band-only core
    try: bb, _ = ob.eval(e); band = max(bb[f] - ob.fix for f in ob.band)
    except RuntimeError: band = None
    ob.close()
    OUT['rules'][mode] = {'m': m, 'e': e, 'exp': ex, 'full': nw * (1 + e + m), 'band': (nw - gw) * (1 + e + m), 'full_bound': ex[str(e)], 'band_bound': band}
    print(f'FFT{N} {VAR} tol {TOL:.4f}: {mode} m {m}, e {e}, full {nw * (1 + e + m)}, band {(nw - gw) * (1 + e + m)}, bound {ex[str(e)]:.4f}, band bound {band}', flush=True)
best = min(OUT['rules'], key=lambda md: OUT['rules'][md]['band']); OUT['pick'] = best
print(f'FFT{N} {VAR}: cheapest band-only rule = {best}')
json.dump(OUT, open(f'{P}/k1/tol_{VAR}_{n}.json', 'w'), indent=1)
