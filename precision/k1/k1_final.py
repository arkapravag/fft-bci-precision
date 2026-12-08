"""b4_final.py (E64): for one FFT size of the 1 kHz setup (bins covering 0-140 Hz): 1 exponent sweep e = 8 .. 3 at each rule's fewest
uniform m for 0.1 uV (sweep_<N>.json), 2 the band-only core: units with no path to a bounded output or whose every value on those
paths is exactly 0 (zero propagation through the bounded-outputs program) are removed; bit counts at e = 5 and a Daisy check
of the band-only core for every rule (removed units FloatBits2e5, the E57 stand-in).
Usage: python3 k1/k1_final.py N  ->  precision/b4/exp_<N>.json, precision/b4/final_<N>.json"""
import sys, json, math, re                                               # standard library
P = __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))); sys.path.insert(0, P)   # precision/ (the folder above this script)
from daisy_oracle import Oracle
N = int(sys.argv[1]); n = str(N); TW = N * int(math.log2(N)) * 215.5 * 2.0 ** -52; E5 = 5
SW = json.load(open(f'{P}/k1/sweep_{n}.json')); need = SW['need']
A = json.load(open(f'{P}/best/best_{n}_rne_full_obs.json')); units, tunits, words = A['units'], A['tunits'], A['words']
src = open(f'{P}/daisy/SpiralFFT{n}_allock1.scala').read()
used = set(re.findall(r'val v_(\w+?)_\d+: Real', src))                   # units on a path to X[0..3]
fx = json.load(open(f'{P}/best/bestfix_{n}_rne_obs.json')).get('max_abs', {})
zero = {u for u in units if fx.get(u, 1) == 0}
isz, vals = {}, {}
for v, rhs in re.findall(r'val (v_\w+): Real = ([^\n]+)', src):         # exact zeros through the bounded-outputs program
    t = rhs.strip().strip('()').split()
    z = lambda a: a in ('0.0', '-0.0') or isz.get(a, False) or bool(re.fullmatch(r'x\d+i', a))
    isz[v] = (len(t) == 3 and t[1] == '*' and (z(t[0]) or z(t[2]))) or (len(t) == 3 and t[1] in '+-' and z(t[0]) and z(t[2]))
    vals.setdefault(re.match(r'v_(\w+?)_\d+$', v).group(1), []).append(isz[v])
zero |= {u for u, zs in vals.items() if all(zs)}
gone = sorted({u for u in units if u not in used} | zero)
nw = len(units) + sum(words.values()); gw = len(gone) + sum(words.get(u, 0) for u in gone); gs = set(gone)
def oracle(mode, m, e, removed=False):
    class U(Oracle):
        def bits_of(self, cfg, v):
            k, l = self.kind[v]
            if k == 'input': return 'FloatBits23rne'
            u = re.match(r'[vw]_(\w+?)_\d+$', v).group(1); mm = 2 if (removed and u in gs) else m
            if k == 'twiddle': return f'FloatBits{mm}e{cfg}rne'
            return f'FloatBits{mm}e{cfg}{mode}'
        def key(self, cfg): return cfg
    o = U(N, 'rne' if mode == 'spiral' else mode, 'alloutk1'); o.fix = float(o.tw_term) - TW; return o
EXP, FIN = {'width': need}, {'words': nw, 'removed_units': gone, 'removed_words': gw, 'float64': 64 * nw, 'float32': 32 * nw, 'rules': {}}
for mode in ('rne', 'trunc', 'spiral'):
    m = need[mode]; o = oracle(mode, m, 8); EXP[mode] = {}
    for e in range(8, 2, -1):
        try: b, _ = o.eval(e); EXP[mode][str(e)] = {f: b[f] - o.fix for f in o.band}
        except RuntimeError: EXP[mode][str(e)] = 'overflow'
    o.close(); ob = oracle(mode, m, E5, removed=True)
    try: bb, _ = ob.eval(E5); band = max(bb[f] - ob.fix for f in ob.band)
    except RuntimeError as x: band = 'refused'
    ob.close()
    full = max(EXP[mode][str(E5)].values()) if isinstance(EXP[mode][str(E5)], dict) else None
    FIN['rules'][mode] = {'m': m, 'full': nw * (1 + E5 + m), 'band': (nw - gw) * (1 + E5 + m), 'full_bound': full, 'band_bound': band}
    print(N, mode, 'm', m, {e: (round(max(r.values()), 5) if isinstance(r, dict) else r) for e, r in EXP[mode].items()}, 'bits full/band', FIN['rules'][mode]['full'], FIN['rules'][mode]['band'], 'band bound', band, flush=True)
print(N, 'removed', len(gone), 'of', nw, 'words:', gone)
json.dump(EXP, open(f'{P}/k1/exp_{n}.json', 'w'), indent=1); json.dump(FIN, open(f'{P}/k1/final_{n}.json', 'w'), indent=1)
