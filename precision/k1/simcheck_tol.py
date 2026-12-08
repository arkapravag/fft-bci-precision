"""simcheck_tol.py (E65): empirical check of the tolerance-study designs (1 kHz, bins covering 0-140 Hz, e = 5).
Every design is run bit-accurately on random N-sample windows of the RESAMPLED (1 kHz) MEArec recordings: each unit result is
rounded to its own fraction width with the rule (rne / trunc), stored twiddles are rounded to nearest at their ROM width, and
values below the smallest normal number of a 5-bit exponent (2^-14) are rounded on the subnormal grid. Inputs are Float32.
The largest error of every kept output against the exact DFT of the same (Float32) window is compared with Daisy's bound.
Designs, per FFT size and variant (strict / practical): the uniform band-only core of the picked rule, and the searched core.
Usage: python3 k1/simcheck_tol.py [WINDOWS_PER_N]  ->  precision/k1/simcheck_tol.json"""
import os, sys, json, glob                                               # standard library
from multiprocessing import Pool                                         # recordings in parallel
import numpy as np, h5py                                                 # data
from scipy.signal import resample_poly                                   # the same resampler as ds_range.py
P = __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))); sys.path.insert(0, P)   # precision/ (the folder above this script)
from spiral_alloc import Core, w2f, rnd_val                              # graph order, true twiddles, nearest rounding
W = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000                   # windows per FFT size
EMIN = 2 - (1 << 4)                                                      # smallest normal exponent of a 5-bit exponent: -14
KEPT = {8: 2, 16: 3, 32: 5}                                              # bins 0 .. K-1 cover 0-140 Hz at 1 kHz

def rnd5(x, m, mode):
    """round float64 array x to m fraction bits with a 5-bit exponent: normal values on their binade's grid,
    values below 2^EMIN on the subnormal grid 2^(EMIN - m); rne = ties to even, trunc = toward zero"""
    x = np.asarray(x, np.float64); ax = np.abs(x)
    e = np.floor(np.log2(np.where(ax > 0, ax, 1.0)))                     # binade of every value (0 for x = 0)
    q = np.exp2(np.maximum(e, EMIN) - m)                                 # spacing of m-bit values there
    y = x / q
    r = np.trunc(y) if mode == 'trunc' else np.rint(y)                   # np.rint rounds half to even
    return np.where(ax > 0, r * q, 0.0)

def load(f):
    """one recording, resampled 32 kHz -> 1 kHz per channel, as Float32 samples (channels x samples)"""
    x = h5py.File(f, 'r')['recordings'][:].astype(np.float64)
    return resample_poly(x, 1, 32, axis=0).T.astype(np.float32)

def run(core, unit_m, tw_m, mode, x, comps):
    """bit-accurate per-unit simulation of the SPIRAL graph on windows x (W x N); returns the max |error| per output"""
    G = core.G; val = {}
    def get(s):
        if s[0] == 'in': return x[:, s[1] // 2] if s[1] % 2 == 0 else np.zeros(len(x))
        return val[s[1] + '#' + str(s[2])]
    for node in core.order:
        u = node.split('#')[0]; m = unit_m.get(u, 23); sa, sb = G['graph'][node + '.a'], G['graph'][node + '.b']
        if node.startswith('m'):                                         # twiddle * data
            w = int(sa[1], 16); h = w2f(w)
            t = h if abs(h) in (0.0, 1.0) else rnd_val(core.tt[w], tw_m.get(u, 23))   # ROM word at its width
            val[node] = rnd5(t * get(sb), m, mode); continue
        a, b = get(sa), get(sb); val[node] = rnd5(a - b if node.startswith('sub') else a + b, m, mode)
    k = np.arange(core.N); out = {}
    for c in comps:                                                      # exact DFT of the same window
        b = int(c[2:c.index(']')]); ang = 2 * np.pi * b * k / core.N
        ex = x @ np.cos(ang) if c.endswith('re') else x @ -np.sin(ang)
        node = '{}#{}'.format(*G['outputs'][c][1:3])
        out[c] = float(np.abs(val[node] - ex).max())
    return out

if __name__ == '__main__':
    files = sorted(glob.glob(f'{P}/raw/raw_*.h5'))
    with Pool(12) as p: REC = p.map(load, files)                        # 768 x (32 x 8000)
    rng = np.random.default_rng(65); res = []
    for N in (8, 16, 32):
        core = Core(N); comps = ['X[0].re'] + [f'X[{b}].{c}' for b in range(1, KEPT[N]) for c in ('re', 'im')]
        r = rng.integers(len(REC), size=W); ch = rng.integers(32, size=W); st = rng.integers(8000 - N + 1, size=W)
        x = np.stack([REC[a][c, s:s + N] for a, c, s in zip(r, ch, st)]).astype(np.float64)   # Float32 values, exact
        for var in ('strict', 'practical'):
            T = json.load(open(f'{P}/k1/tol_{var}_{N}.json')); mode = T['pick']; m0 = T['rules'][mode]['m']
            S = json.load(open(f'{P}/k1/ann_{N}_{mode}_{var}.json'))
            designs = {'band only': {v[1]: m0 for v in S['vars']}, 'after search': None}
            for name in designs:
                xs = S['uniform']['x'] if name == 'band only' else S['best']['x']
                bnd = S['uniform']['bounds'] if name == 'band only' else S['best']['bounds']
                um = {u: mm for (kd, u), mm in zip(S['vars'], xs) if kd == 'u'}; tm = {u: mm for (kd, u), mm in zip(S['vars'], xs) if kd == 'w'}
                seen = run(core, um, tm, mode, x, comps)
                worst_seen, worst_bound = max(seen.values()), max(bnd)
                res.append({'N': N, 'variant': var, 'design': name, 'tol': T['tol'], 'seen': seen, 'worst_seen': worst_seen,
                            'worst_bound': worst_bound, 'inside': worst_seen <= worst_bound, 'ratio': worst_seen / worst_bound})
                print(f'FFT{N} {var:9s} {name:12s}: worst seen {worst_seen:.4f} uV, bound {worst_bound:.4f} uV, '
                      f'ratio {worst_seen / worst_bound:.2f}', flush=True)
    json.dump({'windows_per_N': W, 'results': res}, open(f'{P}/k1/simcheck_tol.json', 'w'), indent=1)
    print('all inside:', all(r['inside'] for r in res))
