"""gen_daisy.py : writes the SPIRAL FFT8 / FFT16 / FFT32 as Daisy Scala programs for the 30-120 Hz outputs (E40).
Source graph: fftN/n<N>/graph.json (the operation graph traced from the Verilog; the same graph spiral_alloc.py uses).
One Daisy function per output component: X0re, X1re, X1im. Each holds, in RTL order, exactly the operations that
output depends on (its cone): adds, subs and multiplies, the multiplies as  twiddle * data  (port a = the ROM twiddle,
as in the RTL). Every multiply is kept, including those by 0 and +-1.
Twiddles: the TRUE value cos/sin(2 pi k / N) as the nearest binary64 literal (0, +-1 exactly), so Daisy itself charges
the rounding of the stored twiddle at the analysed precision. The real program therefore differs from the true DFT only
by the binary64 rounding of the twiddles (< 2^-53 relative each); sweep_daisy.py adds a bound for that.
Inputs: real parts in the box over the 24 raw recordings [-336.99114990234375, 169.02645874023438] uV, imaginary parts
exactly 0; all exact samples (+/- 0.0).
Second variant (E41, per-unit widths): SpiralFFT<N>_alloc.scala, where every non-trivial twiddle is its own stored
value  val w_<unit>: Real = <true twiddle>  (Daisy casts it to that layer's twiddle width), and
SpiralFFT<N>_alloc_vars.json, which gives each variable's layer (graph depth) and kind (unit result / twiddle / input).
Third variant (E44): SpiralFFT<N>_allout.scala / _allout_vars.json, the alloc form for EVERY output, so a per-unit exponent
is range-checked on all the values the unit computes, not only those feeding the band.
Usage: python3 gen_daisy.py  ->  precision/daisy/SpiralFFT<N>_band.scala, _alloc.scala/_vars.json, _allout.scala/_vars.json"""
import os, sys, json, struct                                    # standard library
P = os.path.dirname(os.path.abspath(__file__)); FN = P + '/../fftN'
sys.path.insert(0, FN + '/tools')
from exact import true_twiddle                                   # exact cos / sin of the twiddle a ROM word stands for
LO, HI = '-336.99114990234375', '169.02645874023438'             # input box (exact binary64 / binary32 values)
# E47: BOX_LO / BOX_HI override the box (e.g. measured over 384 recordings), GEN_SUFFIX names the output files
LO, HI = os.environ.get('BOX_LO', LO), os.environ.get('BOX_HI', HI); SUF = os.environ.get('GEN_SUFFIX', '')
COMPS = {'X[0].re': 'X0re', 'X[1].re': 'X1re', 'X[1].im': 'X1im'}   # the outputs that carry 30-120 Hz
# E59: BAND_COMPS restricts the band outputs (e.g. 'X[1].re,X[1].im' for the 75 Hz-bin setup), GEN_N the FFT sizes
if os.environ.get('BAND_COMPS'): COMPS = {k: k.replace('[', '').replace(']', '').replace('.', '') for k in os.environ['BAND_COMPS'].split(',')}   # any outputs, e.g. X[2].re -> X2re (E62)
GEN_N = [int(n) for n in os.environ.get('GEN_N', '8,16,32').split(',')]
def w2f(w): return struct.unpack('<f', struct.pack('<I', w))[0]  # ROM word -> its Float32 value
def gen(N, alloc=False, allout=False):
    G = json.load(open(f'{FN}/n{N}/graph.json'))
    cyc = G['cycles']                                            # schedule: unit -> issue cycle per beat
    nodes = sorted({k.split('.')[0] for k in G['graph']}, key=lambda n: cyc[n.split('#')[0]][int(n.split('#')[1])])   # RTL order
    name = lambda n: 'v_' + n.replace('#', '_')                  # Scala identifier of an operation result
    dep = {}                                                     # layer = depth in the graph (as spiral_alloc.py)
    for n in nodes:
        dep[n] = 1 + max(0 if G['graph'][n + p][0] != 'op' else dep[f"{G['graph'][n + p][1]}#{G['graph'][n + p][2]}"] for p in ('.a', '.b'))
    tw_lets = {}                                                 # alloc: stored-twiddle lets, per multiply node
    def src(s):                                                  # a source: input sample or an operation result
        if s[0] == 'in': return f'x{s[1] // 2}{"r" if s[1] % 2 == 0 else "i"}'
        return name(f'{s[1]}#{s[2]}')
    def expr(n):                                                 # the Scala expression of one operation
        sa, sb = G['graph'][n + '.a'], G['graph'][n + '.b']
        if n.startswith('m'):                                    # multiply: ROM twiddle (port a) * data (port b)
            w = int(sa[1], 16); h = w2f(w)
            if h == 0: lit = '0.0'
            elif abs(h) == 1: lit = '1.0' if h > 0 else '(-1.0)'
            else:
                t = float(true_twiddle(w, N)); lit = repr(t) if t > 0 else f'({repr(t)})'   # nearest binary64 of the true twiddle
                if alloc: tw_lets[n] = lit; lit = 'w_' + n.replace('#', '_')            # alloc: a named stored twiddle
            return f'{lit} * {src(sb)}'
        return f'{src(sa)} {"-" if n.startswith("sub") else "+"} {src(sb)}'
    def cone(out):                                               # the operations an output depends on, in RTL order
        need, todo = set(), [f'{out[1]}#{out[2]}']
        while todo:
            n = todo.pop()
            if n in need: continue
            need.add(n)
            for p in ('.a', '.b'):
                s = G['graph'][n + p]
                if s[0] == 'op': todo.append(f'{s[1]}#{s[2]}')
        return [n for n in nodes if n in need]
    args = ', '.join(f'x{k}{c}: Real' for k in range(N) for c in 'ri')
    pre = ' &&\n      '.join(f'{LO} <= x{k}r && x{k}r <= {HI} && (x{k}r +/- 0.0) && 0.0 <= x{k}i && x{k}i <= 0.0 && (x{k}i +/- 0.0)' for k in range(N))
    out = [f'import daisy.lang._\nimport Real._\n\n// generated by precision/gen_daisy.py from fftN/n{N}/graph.json: SPIRAL FFT{N}, outputs carrying 30-120 Hz\nobject SpiralFFT{N}Band {{']
    comps = ({k: k.replace('[', '').replace(']', '').replace('.', '') for k in G['outputs']} if allout else COMPS)   # allout: every output
    for comp, fn in comps.items():
        o = G['outputs'][comp]; ops = cone(o)
        lines = []
        for n in ops:
            e = expr(n)
            if n in tw_lets: lines.append(f"    val w_{n.replace('#', '_')}: Real = {tw_lets[n]}")   # stored twiddle first
            lines.append(f'    val {name(n)}: Real = {e}')
        body = '\n'.join(lines)
        if alloc:                                                # alloc: only the inputs this output reads (Daisy's
            import re                                            # mixed-precision mode needs a width for every param)
            ins = [(k, c) for k in range(N) for c in 'ri' if re.search(rf'\bx{k}{c}\b', body)]
            fargs = ', '.join(f'x{k}{c}: Real' for k, c in ins)
            fpre = ' &&\n      '.join((f'{LO} <= x{k}r && x{k}r <= {HI} && (x{k}r +/- 0.0)' if c == 'r' else
                                       f'0.0 <= x{k}i && x{k}i <= 0.0 && (x{k}i +/- 0.0)') for k, c in ins)
        else: fargs, fpre = args, pre
        out.append(f'  def {fn}({fargs}): Real = {{\n    require({fpre})\n{body}\n    {name(f"{o[1]}#{o[2]}")}\n  }}\n')
        print(f'FFT{N} {fn}: {len(ops)} operations', flush=True)
    os.makedirs(f'{P}/daisy', exist_ok=True)
    tag = 'allout' if allout else 'alloc' if alloc else 'band'
    if alloc: out[0] = out[0].replace(f'object SpiralFFT{N}Band', f'object SpiralFFT{N}{"AllOut" if allout else "Alloc"}')
    tag += SUF
    open(f'{P}/daisy/SpiralFFT{N}_{tag}.scala', 'w').write('\n'.join(out) + '}\n')
    if alloc:                                                    # variable -> (kind, layer) for the precision files
        V = {name(n): ['unit', dep[n]] for n in nodes}
        V.update({'w_' + n.replace('#', '_'): ['twiddle', dep[n]] for n in tw_lets})
        V.update({f'x{k}{c}': ['input', 0] for k in range(N) for c in 'ri'})
        json.dump({'functions': list(comps.values()), 'band': list(COMPS.values()), 'vars': V, 'units': {n: dep[n] for n in nodes},
                   'twiddles': {n: dep[n] for n in tw_lets}}, open(f'{P}/daisy/SpiralFFT{N}_{tag}_vars.json', 'w'), indent=0)
# allout (E44): every output X[k].re / X[k].im as its own function, so Daisy range-checks every value of every unit
for N in GEN_N: gen(N); gen(N, alloc=True); gen(N, alloc=True, allout=True)
