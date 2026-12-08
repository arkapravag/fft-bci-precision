"""spiral_alloc.py : per-layer precision allocation for the SPIRAL FFT8 / FFT16 / FFT32 cores that minimises the PROVEN
worst-case error of the outputs carrying 30-120 Hz, at MEArec's fs = 32 kHz.
Relevant outputs: bins are fs/N = 4 / 2 / 1 kHz apart, so 30-120 Hz lies inside bin 0; a 30-120 Hz tone puts at most
~33% of its energy in bin 1 and < 10% in any other (see the leakage check in README.md). Components bounded:
X[0].re, X[1].re, X[1].im (X[0].im is 0 for real input; X[N-1] = conj X[1]).
Dataflow: fftN/n<N>/graph.json (the proven operation graph). Layer = depth in the graph; every hardware unit belongs
to one layer, so a per-layer precision is a per-unit width. Variables: m[d] for every layer d (fraction bits of the
results of its units) and t[d] for every multiply layer (fraction bits of its stored twiddles).
Bound (exact decomposition as in fftN/tools/upper.py): every value v = I_v.x + L_v.x + r_v with |r_v| <= n_v, I = exact
DFT form (true twiddles), L = the stored-twiddle error, n = rounding noise propagated worst case; for an output
  |hw - exact| <= max over the box |L.x| + n.
Per-operation rule at precision m (unbounded exponent; the request: ignore range):
  'rne'   : |e| <= 1/2 ulp_m(result)          'trunc' : |e| < ulp_m(result)
  ulp_m(r) <= 2^(floor(log2 M) - m), M = proven bound on |result| (form max over the box + incoming noise).
  'spiral': the SPIRAL RTL units' own rules, proved by SymbiYosys at m = 23 (Float32) and scaled to width m:
            add/sub |e| <= 2 ulp_m(larger operand)(1 + 2^-8) + 2^-125; multiply |e| < ulp_m(result) + 2^-125;
            x0 exact; x+-1 and + 0 exact (+ 2^-125). A unit narrower than its operand first truncates it: < ulp_m(op).
            PROVEN ONLY AT m = 23: other widths assume a width-scaled copy of the same RTL (not proved).
  x0 is exact; x+-1 and an add with an exact 0 are exact when the operand already has <= m fraction bits, else rounded.
n is carried as a vector over the variables, n = sum_v C_v 2^-m_v (+ an absolute part), so the bound is linear in
2^-m_v for fixed binades: the allocation (greedy + local search) uses that, and every reported design is re-evaluated.
Numerics: float64 forms with outward inflation (binade of M * (1 + 1e-12), final bound * (1 + 1e-9)).
Cost: streaming hardware, one physical unit per graph unit. Adder: (max(input fraction bits, m) + 1) cells; multiplier:
(data fraction bits + 1)(twiddle fraction bits + 1) array cells + (m + 1); a multiplier unit that only ever sees the
twiddles 0 / +-1 is a sign / zero mux, (max(input bits, m) + 1). Normalised to all-Float32 (m = t = 23) = 1."""
import sys, os, json, math, struct                             # standard library
from collections import Counter
import numpy as np                                             # forms over the 2N input words
P = os.path.dirname(os.path.abspath(__file__)); FN = P + '/../fftN'
sys.path.insert(0, FN + '/tools')
from exact import true_twiddle                                 # exact cos/sin (Fractions, 1e-60)
LO, HI = -336.99114990234375, 169.02645874023438               # box over every sample of the 24 raw recordings
def w2f(w): return struct.unpack('<f', struct.pack('<I', w))[0]
def binade(M): return math.floor(math.log2(M * (1 + 1e-12)))
def rnd_val(v, m):                                              # v rounded to m fraction bits, nearest-even
    if v == 0 or m is None: return v
    e = math.floor(math.log2(abs(v))); q = 2.0 ** (e - m); return round(v / q) * q
class Core:
    def __init__(self, N):
        self.N = N; G = json.load(open(f'{FN}/n{N}/graph.json')); self.G = G; NV = 2 * N; self.NV = NV
        self.order = sorted({k.split('.')[0] for k in G['graph']}, key=lambda n: G['cycles'][n.split('#')[0]][int(n.split('#')[1])])
        dep = {}
        def d(s): return 0 if s[0] != 'op' else dep[f'{s[1]}#{s[2]}']
        for n in self.order: dep[n] = 1 + max(d(G['graph'][n + '.a']), d(G['graph'][n + '.b']))
        self.dep = dep; self.D = max(dep.values())
        self.kind = {d_: ('mul' if n.startswith('m') else 'add') for n, d_ in dep.items() for d_ in [dep[n]]}
        self.layer_kind = {}; self.units = Counter()
        for n, l in dep.items():
            self.layer_kind[l] = 'mul' if n.startswith('m') else 'add'
        self.triv_units = Counter()                            # per layer: multiplier units that only see 0 / +-1
        for u in {n.split('#')[0] for n in dep}:
            l = dep[next(n for n in dep if n.startswith(u + '#'))]; self.units[l] += 1
            if u.startswith('m') and all(abs(w2f(int(G['graph'][n + '.a'][1], 16))) in (0.0, 1.0) for n in dep if n.startswith(u + '#')):
                self.triv_units[l] += 1
        self.mul_layers = sorted(l for l, k in self.layer_kind.items() if k == 'mul')
        self.tt = {}
        for n in self.order:
            if n.startswith('m'):
                w = int(G['graph'][n + '.a'][1], 16)
                if w not in self.tt: self.tt[w] = float(true_twiddle(w, N))
        names = {f'{v[1]}#{v[2]}': k for k, v in G['outputs'].items()}
        self.comps = ['X[0].re', 'X[1].re', 'X[1].im']
        self.out_node = {k: f'{v[1]}#{v[2]}' for k, v in G['outputs'].items() if k in self.comps}
        lo, hi = np.full(NV, LO), np.full(NV, HI); lo[1::2] = 0; hi[1::2] = 0   # imaginary inputs exactly 0
        self.lo, self.hi = lo, hi
    def mabs(self, c): return float(max(np.clip(c, 0, None) @ self.hi + np.clip(c, None, 0) @ self.lo,
                                       -(np.clip(c, 0, None) @ self.lo + np.clip(c, None, 0) @ self.hi)))
    def evaluate(self, cfg, mode='rne'):
        """cfg: {'m': {layer: bits}, 't': {mul layer: bits}}. Returns per component the bound and its parts, and the
        coefficient vector C (bound = T + abs + sum_v C_v 2^-m_v at these binades)."""
        G, NV = self.G, self.NV; rho = 0.5 if mode == 'rne' else 1.0; spiral = mode == 'spiral'
        Z = np.zeros(NV); val = {}
        def get(s):                                            # (I, L, noise dict, abs noise, fraction bits)
            if s[0] == 'in':
                if s[1] % 2 == 1: return (Z, Z, {}, 0.0, 0)   # imaginary input: exact 0
                u = Z.copy(); u[s[1]] = 1; return (u, Z, {}, 0.0, 23)
            return val[s[1] + '#' + str(s[2])]
        def scale(nv, k): return {v: k * c for v, c in nv.items()}
        def addn(a, b):
            r = dict(a)
            for v, c in b.items(): r[v] = r.get(v, 0) + c
            return r
        def ntot(nv, ab): return ab + sum(c * 2.0 ** -self.bits(cfg, v) for v, c in nv.items())
        TINY = getattr(self, 'tiny', 2.0 ** -125)              # SPIRAL: flush-to-zero allowance, 2^(emin + 1); Float32
                                                               # emin = -126; sweep.py sets self.tiny for narrower exponents
        def narrow(nv, M, p, m, key):                          # SPIRAL unit narrower than its operand: the operand is
            if not spiral or p <= m or M == 0: return nv       # first truncated to m bits, error < ulp_m(operand)
            return addn(nv, {key: 2.0 ** binade(M)})
        for node in self.order:
            l = self.dep[node]; m = cfg['m'][l]; key = ('m', l); sa, sb = G['graph'][node + '.a'], G['graph'][node + '.b']
            if node.startswith('m'):
                w = int(sa[1], 16); tw_hw32 = w2f(w); ttrue = self.tt[w]
                Ib, Lb, nb, ab, pb = get(sb)
                if tw_hw32 == 0: val[node] = (Z, Z, {}, 0.0, 0); continue
                if abs(tw_hw32) == 1:                          # x +-1
                    I, L = tw_hw32 * Ib, tw_hw32 * Lb
                    if spiral:                                 # proven exact for normal operands, + flush allowance
                        Mb = self.mabs(Ib) + self.mabs(Lb) + ntot(nb, ab)
                        val[node] = (I, L, narrow(nb, Mb, pb, m, key), ab + TINY, min(pb, m)); continue
                    if pb <= m: val[node] = (I, L, nb, ab, pb); continue
                    M = self.mabs(Ib + Lb) + ntot(nb, ab)
                    val[node] = (I, L, addn(nb, {key: rho * 2.0 ** binade(M)}) if M > 0 else nb, ab, m); continue
                t = rnd_val(ttrue, cfg['t'][l])                # stored twiddle at this layer's precision (nearest)
                I = ttrue * Ib; L = t * Lb + (t - ttrue) * Ib
                if spiral:                                     # operand bound as in upper.py; unit error < ulp(result)
                    Mb = self.mabs(Ib) + self.mabs(Lb) + ntot(nb, ab); M = abs(t) * Mb
                    nb2 = narrow(nb, Mb, pb, m, key)
                    val[node] = (I, L, addn(scale(nb2, abs(t)), {key: 2.0 ** binade(M)}), abs(t) * ab + TINY, m); continue
                M = abs(t) * (self.mabs(Ib + Lb) + ntot(nb, ab))
                val[node] = (I, L, addn(scale(nb, abs(t)), {key: rho * 2.0 ** binade(M)} if M > 0 else {}), abs(t) * ab, m); continue
            Ia, La, na, aa, pa = get(sa); Ib, Lb, nb, ab, pb = get(sb)
            if node.startswith('sub'): Ib, Lb = -Ib, -Lb
            za = not Ia.any() and not La.any() and not na and aa == 0; zb = not Ib.any() and not Lb.any() and not nb and ab == 0
            if za and zb: val[node] = (Z, Z, {}, 0.0, 0); continue
            if za or zb:                                       # a copy of the other operand
                I, L, nn, aa2, pp = (Ib, Lb, nb, ab, pb) if za else (Ia, La, na, aa, pa)
                if spiral:                                     # proven exact copy (add_zero), + flush allowance
                    Mo = self.mabs(I) + self.mabs(L) + ntot(nn, aa2)
                    val[node] = (I, L, narrow(nn, Mo, pp, m, key), aa2 + TINY, min(pp, m)); continue
                if pp <= m: val[node] = (I, L, nn, aa2, pp); continue
                M = self.mabs(I + L) + ntot(nn, aa2)
                val[node] = (I, L, addn(nn, {key: rho * 2.0 ** binade(M)}), aa2, m); continue
            I, L = Ia + Ib, La + Lb; a2 = aa + ab
            if spiral:                                         # 2 ulp of the larger operand (1 + 2^-8) + flush
                Ma = self.mabs(Ia) + self.mabs(La) + ntot(na, aa); Mb = self.mabs(Ib) + self.mabs(Lb) + ntot(nb, ab)
                nn = addn(narrow(na, Ma, pa, m, key), narrow(nb, Mb, pb, m, key))
                val[node] = (I, L, addn(nn, {key: 2 * 2.0 ** binade(max(Ma, Mb)) * (1 + 2.0 ** -8)}), a2 + TINY, m); continue
            nn = addn(na, nb)
            M = self.mabs(I + L) + ntot(nn, a2)
            val[node] = (I, L, addn(nn, {key: rho * 2.0 ** binade(M)}) if M > 0 else nn, a2, m)
        if getattr(self, 'record', False):                    # sweep.py: proven magnitude bound of every node's hw value
            self.last_mag = {n: self.mabs(v[0]) + self.mabs(v[1]) + ntot(v[2], v[3]) for n, v in val.items()}
        res = {}
        for c, node in self.out_node.items():
            I, L, nv, ab, _ = val[node]; comp = 0 if c.endswith('re') else 1   # the output word is already re or im
            T = self.mabs(L)
            res[c] = {'bound': (T + ntot(nv, ab)) * (1 + 1e-9), 'twiddle': T, 'C': {f'{k[0]}{k[1]}': v for k, v in nv.items()}, 'abs': ab}
        return res
    @staticmethod
    def bits(cfg, v): return cfg['m'][v[1]] if v[0] == 'm' else cfg['t'][v[1]]
    def cost(self, cfg):
        """Cells: adders (max(in bits, m) + 1), multipliers (data bits + 1)(twiddle bits + 1) + (m + 1); per unit."""
        c = 0.0
        for l in range(1, self.D + 1):
            pin = 23 if l == 1 else cfg['m'][l - 1]
            if self.layer_kind[l] == 'mul':                    # a unit that only multiplies by 0 / +-1 is a sign / zero mux
                full = self.units[l] - self.triv_units[l]
                c += full * ((pin + 1) * (cfg['t'][l] + 1) + cfg['m'][l] + 1) + self.triv_units[l] * (max(pin, cfg['m'][l]) + 1)
            else: c += self.units[l] * (max(pin, cfg['m'][l]) + 1)
        return c
    def uniform(self, b): return {'m': {l: b for l in range(1, self.D + 1)}, 't': {l: b for l in self.mul_layers}}
def objective(res): return max(r['bound'] for r in res.values())   # the worst of the three components
def score(res): return (max(r['bound'] for r in res.values()), sum(r['bound'] for r in res.values()))   # worst, then sum
def allocate(core, mode, budget, lo_bits=4, hi_bits=30):
    """Greedy on the marginal decrease of the SUM of the component bounds per unit cost, from all-lo_bits, until the
    cost budget (the worst-of-three objective alone plateaus: one more bit in one layer rarely lowers the maximum);
    then local search with (+1, -1) and (+1) bit moves on (worst, sum). Every candidate is evaluated exactly."""
    cfg = core.uniform(lo_bits); vars_ = [('m', l) for l in range(1, core.D + 1)] + [('t', l) for l in core.mul_layers]
    get = lambda c, v: c[v[0]][v[1]]
    def put(c, v, b): c = {'m': dict(c['m']), 't': dict(c['t'])}; c[v[0]][v[1]] = b; return c
    # moves: one variable, or a run of 2-3 consecutive layers together (an exact x1 / +0 layer stays exact only if it
    # is at least as precise as the layer feeding it, so raising one layer alone can just move the rounding along)
    groups = [[v] for v in vars_] + [[('m', l + i) for i in range(k)] for k in (2, 3) for l in range(1, core.D + 2 - k)]
    # a rounded twiddle can stay the same over several bit counts (sqrt(2)/2 at 7 and 8 bits), so twiddle variables
    # also move by 2..6 bits at once
    ups = [(g, 1) for g in groups] + [([v], d) for v in vars_ if v[0] == 't' for d in range(2, 7)]
    def step(c, g, d):
        for v in g:
            b = get(c, v) + d
            if b < lo_bits or b > hi_bits: return None
            c = put(c, v, b)
        return c
    tot = lambda r: sum(x['bound'] for x in r.values())
    cur = tot(core.evaluate(cfg, mode)); cc = core.cost(cfg)
    while True:
        best = None
        for g, d in ups:
            c2 = step(cfg, g, d)
            if c2 is None: continue
            k2 = core.cost(c2)
            if k2 > budget: continue
            o2 = tot(core.evaluate(c2, mode)); gain = (cur - o2) / max(k2 - cc, 1e-9)
            if best is None or gain > best[0]: best = (gain, c2, o2, k2)
        if best is None or best[0] <= 0: break
        _, cfg, cur, cc = best
    cur = score(core.evaluate(cfg, mode)); improved = True
    while improved:                                            # local search: add a bit, or move one between variables
        improved = False
        moves = [(u, None) for u in ups] + [(u, h) for u in ups for h in groups if u[0] != h]
        for (g, d), h in moves:
            c2 = step(cfg, g, d)
            if c2 is not None and h: c2 = step(c2, h, -1)
            if c2 is None: continue
            k2 = core.cost(c2)
            if k2 > budget: continue
            o2 = score(core.evaluate(c2, mode))
            if o2[0] < cur[0] * (1 - 1e-12) or (o2[0] <= cur[0] and o2[1] < cur[1] * (1 - 1e-12)):
                cfg, cur, cc, improved = c2, o2, k2, True
    return cfg, cur[0], cc
def min_cost(core, mode, target, hi_budget, iters=8):
    """The cheapest allocation found whose proven bound is <= target: bisection on the budget of allocate()."""
    lo_b, hi_b, best = core.cost(core.uniform(4)), hi_budget, None
    for _ in range(iters):
        mid = (lo_b + hi_b) / 2; cfg, ob, oc = allocate(core, mode, mid)
        if ob <= target: hi_b, best = mid, (cfg, ob, oc)
        else: lo_b = mid
    return best
if __name__ == '__main__':
    out = {}
    for N in [int(a) for a in sys.argv[1:]] or [8, 16, 32]:
        core = Core(N); ref = core.cost(core.uniform(23))
        # check against the proven upper.py bookkeeping: SPIRAL rules, Float32 everywhere
        chk = core.evaluate(core.uniform(23), 'spiral')       # the original core: must equal upper.py
        print(f'FFT{N}: {core.D} layers, multiply layers {core.mul_layers}; SPIRAL Float32 proven: ' +
              ', '.join(f'{c} {r["bound"]:.4e}' for c, r in chk.items()), flush=True)
        rows = []
        for mode in os.environ.get('MODES', 'rne,trunc,spiral').split(','):
            for b in (7, 10, 16, 23):                          # bfloat16, Float16, 16 bits, Float32 significands
                u = core.uniform(b); ub = objective(core.evaluate(u, mode)); uc = core.cost(u)
                cfg, ob, oc = allocate(core, mode, uc)
                mc = min_cost(core, mode, ub, uc)                   # same proven bound as uniform, least cost
                rows.append({'min_cost': mc[2] / ref if mc else None, 'min_cost_cfg': mc[0] if mc else None, 'min_cost_bound': mc[1] if mc else None,'mode': mode, 'uniform_bits': b, 'uniform_bound': ub, 'cost': uc / ref, 'opt_bound': ob, 'opt_cost': oc / ref,
                             'opt_cfg': cfg, 'opt_parts': {c: r['bound'] for c, r in core.evaluate(cfg, mode).items()}})
                print(f'  {mode:5s} budget = uniform m={b:2d} (cost {uc / ref:.3f}): uniform {ub:.4e} -> allocated {ob:.4e} '
                      f'({ub / ob:.2f}x); same bound for cost {mc[2] / ref if mc else float("nan"):.3f}  m={[cfg["m"][l] for l in range(1, core.D + 1)]} t={[cfg["t"][l] for l in core.mul_layers]}', flush=True)
        out[f'FFT{N}'] = {'layers': core.D, 'layer_kind': core.layer_kind, 'units': dict(core.units), 'mul_layers': core.mul_layers,
                          'spiral_float32': {c: r['bound'] for c, r in chk.items()}, 'rows': rows}
    if os.path.exists(f'{P}/spiral_alloc.json'):              # merge: keep rows of modes not rerun now
        old = json.load(open(f'{P}/spiral_alloc.json'))
        for k, v in out.items():
            if k in old:
                done = {r['mode'] for r in v['rows']}; v['rows'] = [r for r in old[k]['rows'] if r['mode'] not in done] + v['rows']
    json.dump(out, open(f'{P}/spiral_alloc.json', 'w'), indent=1, default=str)
