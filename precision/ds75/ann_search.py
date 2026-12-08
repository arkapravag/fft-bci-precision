"""ann_search.py (E60): per-unit fraction search for the band-only core of FFT<ANN_N>, rule ANN_MODE (rne | trunc), 75 Hz setup
(X[1] only, [-489.4, 239.4] uV, e = 5). 1 greedy descent from the uniform design: each round tries every knob -1 (in
parallel), keeps the proven one with the smallest bound; 2 stage-aware annealing chains from the greedy design (moves and
energy as ann8_run.py); 3 the systematic stage split around the best design when it has at most 20 000 candidates.
Usage: ANN_N=16 ANN_MODE=rne python3 ds75/ann_search.py [CHAINS] [STEPS]  ->  precision/ds75/ann_<N>_<mode>.json"""
import sys, os, json, math, random, time, itertools                      # standard library
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ann_common import *
CHAINS, STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 8, int(sys.argv[2]) if len(sys.argv) > 2 else 2000
BY = {s: [i for i, v in enumerate(VARS) if STAGE[v] == s] for s in STAGES}; ORDER = [s for s in STAGES if s != 'ROM']
OUTF = f'{P}/{SET}/ann_{N}_{MODE}' + (f'_{VARIANT}' if VARIANT else '') + '.json'   # ds75/ (E60), b4/ (E62), k1/ (E64, E65 variants)
_o = None
def score(x):
    global _o
    if _o is None: _o = oracle()
    b, v = bound(_o, x); return list(x), cost(x), b, v
def save(state): json.dump(state, open(OUTF, 'w'), indent=1)          # written after every phase (the page reads it)
def energy(k, b): over = max(0.0, b / TOL - 1); return k + (4 + 40 * over if over > 0 else 0) + 0.5 * min(b / TOL, 2)
GAIN = {}
def propose(x, rng):
    y = list(x); kind = rng.choices(['single', 'transfer', 'stage', 'swap', 'split'], [0.25, 0.25, 0.1, 0.15, 0.25])[0]
    if kind == 'single': i = rng.randrange(len(VARS)); y[i] += rng.choice([-1, -1, 1])
    elif kind == 'transfer': a, b = rng.sample(STAGES, 2); y[rng.choice(BY[a])] -= 1; y[rng.choice(BY[b])] += 1
    elif kind == 'stage': d = rng.choice([-1, -1, 1]); [y.__setitem__(i, y[i] + d) for i in BY[rng.choice(STAGES)]]
    elif kind == 'swap':
        a, b = rng.sample(STAGES, 2)
        for i in BY[a]: y[i] -= 1
        for i in rng.sample(BY[b], min(len(BY[b]), rng.randint(1, max(1, len(BY[a]) - 1)))): y[i] += 1
    else:
        cut = rng.randint(1, len(ORDER) - 1); early = [i for s in ORDER[:cut] for i in BY[s]]; late = [i for s in ORDER[cut:] + ['ROM'] for i in BY[s]]
        for i in early: y[i] -= 1
        for i in set(rng.choices(late, [GAIN.get(STAGE[VARS[i]], 1e-4) for i in late], k=max(1, len(early) - rng.choice([1, 1, 2])))): y[i] += 1
    return [min(HI, max(LO, v)) for v in y], kind
def chain(seed, start, gain):
    GAIN.update(gain); rng = random.Random(seed); o = oracle(); x = list(start); b, _ = bound(o, x); k = cost(x); En = energy(k, b)
    best = {'cost': k, 'bound': b, 'x': list(x)}
    for s in range(STEPS):
        T = 4.0 * (1 - s / STEPS) + 0.05; y, kind = propose(x, rng); by, _ = bound(o, y); ky = cost(y); Ey = energy(ky, by)
        if by <= TOL and (ky, by) < (best['cost'], best['bound']): best = {'cost': ky, 'bound': by, 'x': list(y), 'move': kind}
        if Ey <= En or rng.random() < math.exp(-(Ey - En) / T): x, b, k, En = y, by, ky, Ey
    o.close(); return best
if __name__ == '__main__':
    t0 = time.time(); pool = Pool(int(os.environ.get('ANN_POOL', 12)))
    x, k0, b0, v0 = pool.map(score, [X0])[0]; st = {'N': N, 'mode': MODE, 'vars': VARS, 'uniform': {'x': X0, 'cost': k0, 'bounds': v0}}
    sm = {}                                                              # stage map: what +1 bit buys per stage
    for s in STAGES:
        y = list(X0); [y.__setitem__(i, y[i] + 1) for i in BY[s]]; sm[s] = pool.map(score, [y])[0][2]
    gain = {s: max(0.0, b0 - sm[s]) + 1e-4 for s in STAGES}
    b, path = b0, []
    while True:                                                          # greedy descent
        cands = []
        for i in range(len(VARS)):
            if x[i] > LO: y = list(x); y[i] -= 1; cands.append(y)
        res = [r for r in pool.map(score, cands) if r[2] <= TOL]
        if not res: break
        y, k, b, v = min(res, key=lambda r: r[2]); x = y; path.append([k, b])
    gk, gb, gv = cost(x), b, pool.map(score, [x])[0][3]
    st['greedy'] = {'x': x, 'cost': gk, 'bounds': gv, 'rounds': len(path)}; st['best'] = dict(st['greedy'], name='greedy'); save(st)
    print(f'FFT{N} {MODE}: uniform {k0} ({b0:.5f}) -> greedy {gk} ({gb:.5f}), {time.time() - t0:.0f}s', flush=True)
    pool.close()
    with Pool(CHAINS) as p: chains = p.starmap(chain, [(s, x, gain) for s in range(CHAINS)])
    bc = min(chains, key=lambda c: (c['cost'], c['bound']))
    pool = Pool(12)
    if (bc['cost'], bc['bound']) < (gk, gb):
        v = pool.map(score, [bc['x']])[0][3]; st['annealing'] = {'x': bc['x'], 'cost': bc['cost'], 'bounds': v}; st['best'] = dict(st['annealing'], name='annealing')
    st['chains'] = {'n': CHAINS, 'steps': STEPS}; save(st)
    print(f'  annealing best {bc["cost"]} ({bc["bound"]:.5f}), {time.time() - t0:.0f}s', flush=True)
    xb = st['best']['x']; cands = []
    for cut in range(1, len(ORDER)):                                     # systematic stage split around the best
        early = [i for s in ORDER[:cut] for i in BY[s]]; late = [i for s in ORDER[cut:] + ['ROM'] for i in BY[s]]
        n = len(early) - 1
        if 1 <= n <= len(late) and math.comb(len(late), n) <= 20000:
            for up in itertools.combinations(late, n):
                y = list(xb)
                for i in early: y[i] -= 1
                for i in up: y[i] += 1
                if min(y) >= LO: cands.append(y)
    if cands:
        ok = sorted([r for r in pool.map(score, cands, chunksize=20) if r[2] <= TOL], key=lambda r: (r[1], r[2]))
        if ok and (ok[0][1], ok[0][2]) < (st['best']['cost'], max(st['best']['bounds'])):
            st['split'] = {'x': ok[0][0], 'cost': ok[0][1], 'bounds': ok[0][3]}; st['best'] = dict(st['split'], name='systematic split')
    st['split_tried'] = len(cands); st['seconds'] = time.time() - t0; save(st); pool.close()
    print(f'  final {st["best"]["cost"]} ({max(st["best"]["bounds"]):.5f}) by {st["best"]["name"]}, split tried {len(cands)}, {time.time() - t0:.0f}s', flush=True)
