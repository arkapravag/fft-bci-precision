"""ann_common.py (E60): design space for annealing the band-only core of FFT<ANN_N> with rule ANN_MODE, 75 Hz-bin setup (X[1].re / X[1].im only,
input range [-489.4, 239.4] uV), rounding, 5-bit exponent. Knobs: the fraction width of every unit that reaches X[1]
(not the zero-only lanes) and of every twiddle ROM. Removed units (x1_final.json) are FloatBits2e5, the stand-in for
removing them. Cost = sum over kept units (1 + 5 + m) + ROM words (1 + 5 + t)."""
import sys, json, re, math                                               # standard library
P = __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))); sys.path.insert(0, P)   # precision/ (the folder above this script)
from daisy_oracle import Oracle                                          # persistent Daisy (AllocRunner)
import os
N, MODE, E = int(os.environ.get('ANN_N', 8)), os.environ.get('ANN_MODE', 'rne'), 5
TOL = float(os.environ.get('ANN_TOL', 0.1))                            # error tolerance on every kept output (E65: per FFT)
VARIANT = os.environ.get('ANN_VARIANT', '')                              # E65: 'strict' / 'practical' (reads k1/tol_<variant>_<N>.json)
A = json.load(open(f'{P}/best/best_{N}_rne_full_obs.json'))
SET = os.environ.get('ANN_SET', 'ds75')                                 # ds75: X[1] only (E60); b4: first four bins (E62)
FIN = json.load(open(f'{P}/ds75/x1_final.json'))[str(N)] if SET == 'ds75' else json.load(open(f'{P}/{SET}/final_{N}.json'))
if VARIANT: FIN = json.load(open(f'{P}/{SET}/tol_{VARIANT}_{N}.json'))   # this variant's uniform widths and removal set
TAG = {'ds75': 'alloutds75', 'b4': 'alloutb4', 'k1': 'alloutk1'}[SET]   # b4: first four bins (E62); k1: 1 kHz, bins to 140 Hz (E64)
UNITS, TUNITS, WORDS, LAYER = A['units'], A['tunits'], A['words'], A['unit_layer']
GONE = set(FIN['removed_units'])                                         # removed: no path to X[1] or always 0
KEPT = [u for u in sorted(UNITS, key=lambda u: (LAYER[u], u)) if u not in GONE]
ROMS = [u for u in sorted(TUNITS) if u not in GONE]
VARS = [('u', u) for u in KEPT] + [('w', u) for u in ROMS]
STAGE = {v: (f'L{LAYER[v[1]]}' if v[0] == 'u' else 'ROM') for v in VARS}
STAGES = sorted(set(STAGE.values()), key=lambda s: (s == 'ROM', s))
LO, HI = 2, 24
X0 = [FIN['rules'][MODE]['m']] * len(VARS)                              # the uniform design at this rule's width
TW = N * int(math.log2(N)) * {'k1': 215.5}.get(SET, 489.4) * 2.0 ** -52   # twiddle-literal term: max |input| of this set's range
class O(Oracle):
    """cfg = knob vector: kept units / ROMs FloatBits<m>e5, removed units FloatBits2e5"""
    def bits_of(self, x, v):
        k, l = self.kind[v]
        if k == 'input': return 'FloatBits23rne'
        u = re.match(r'[vw]_(\w+?)_\d+$', v).group(1)
        if u in GONE: return f'FloatBits2e{E}{self.mode if k != "twiddle" else "rne"}'
        m = x[VI[('w' if k == 'twiddle' else 'u', u)]]
        return f'FloatBits{m}e{E}{"rne" if k == "twiddle" else self.mode}'
    def key(self, x): return tuple(x)
VI = {v: i for i, v in enumerate(VARS)}
def oracle(): o = O(N, MODE, TAG); o.fix = float(o.tw_term) - TW; return o
def bound(o, x):
    """worst of X1re, X1im vs the true DFT, and both; inf if Daisy refuses"""
    try: b, _ = o.eval(list(x))
    except RuntimeError: return float('inf'), None
    v = [b[f] - o.fix for f in o.band]; return max(v), v
def cost(x): return sum((1 + E + m) * (WORDS[v[1]] if v[0] == 'w' else 1) for v, m in zip(VARS, x))
