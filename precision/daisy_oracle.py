"""daisy_oracle.py : Daisy as the error oracle for per-layer precision allocations (E41). One long-running Daisy process
(daisy.tools.AllocRunner, -Dfloatbits.perUnit=true -Dfloatbits.exactTrivial=true) per FFT size and rounding mode;
each allocation is written as a Daisy mixed-precision file and Daisy returns the exact error bound of every output.
Allocation cfg = {'m': {layer: fraction bits of every unit result in that layer}, 't': {multiply layer: fraction bits
of its stored twiddles}}. Units round with the mode ('rne' / 'trunc'); stored twiddles are rounded to nearest (ROM).
Inputs are the 23-bit samples (exact). Bound vs the true DFT = Daisy's bound + the binary64 twiddle-literal term.
Cost (bits) = sum over physical units of their result word (1 sign + 8 exponent + m) + sum over stored non-trivial
twiddle words of (1 + 8 + t); the original SPIRAL core (all Float32) = 32 bits for every one of them."""
import os, re, json, math, subprocess, hashlib               # standard library
from fractions import Fraction                               # exact bounds
P = os.path.dirname(os.path.abspath(__file__)); D = os.path.abspath(P + '/../daisy/daisy-spiral-fp32')
CP = re.search(r'^SCALACLASSPATH="([^"]+)"', open(D + '/daisy').read(), re.M).group(1)   # classpath of the built Daisy
EXP = 8                                                      # exponent bits in the cost (as the original Float32)
class Oracle:
    def __init__(self, N, mode, tag=None):
        # E46: DAISY_TAG picks a program variant (e.g. alloc_ops_s1.20: measured data constraints in the precondition)
        # and DAISY_RANGE the range method (affineLP reads those constraints); defaults: the plain box programs
        tag = tag or os.environ.get('DAISY_TAG', 'alloc')
        # tag 'alloc': the three band outputs; 'allout': every output (bound still = worst band output, but Daisy
        # range-checks every function, so an overflow anywhere rejects the design)
        self.N, self.mode, self.tag = N, mode, tag
        meta = json.load(open(f'{P}/daisy/SpiralFFT{N}_{tag}_vars.json'))
        src = open(f'{P}/daisy/SpiralFFT{N}_{tag}.scala').read()
        self.band = meta.get('band', meta['functions'])
        self.fvars = {}                                      # function -> its variables (params + lets)
        for fn in meta['functions']:
            body = src[src.index(f'  def {fn}('):]; body = body[:body.index('\n  }\n')]
            ops = body[body.index('val '):]                       # the operations (after the precondition)
            used = [f'x{k}{c}' for k in range(N) for c in 'ri' if re.search(rf'\bx{k}{c}\b', ops)]   # inputs it reads
            self.fvars[fn] = used + re.findall(r'val (\w+): Real', body)
        self.kind = meta['vars']                             # var -> [kind, layer]
        self.layers = sorted(set(meta['units'].values()))    # 1 .. D
        self.tw_layers = sorted(set(meta['twiddles'].values()))   # multiply layers with non-trivial twiddles
        # physical units per layer (a unit serves several beats) and stored twiddle words per multiply layer
        units = {}; [units.setdefault(l, set()).add(n.split('#')[0]) for n, l in meta['units'].items()]
        self.n_units = {l: len(u) for l, u in units.items()}
        self.n_words = {l: sum(1 for v in meta['twiddles'].values() if v == l) for l in self.tw_layers}
        self.tw_term = Fraction(N * 337 * int(math.log2(N)), 2 ** 52)   # binary64 twiddle literals vs true twiddles
        os.makedirs(f'{P}/daisy/alloc_tmp', exist_ok=True)
        self.p = subprocess.Popen(['java', '-Xmx3G', '-Xss64m', '-Dfloatbits.perUnit=true', '-Dfloatbits.exactTrivial=true',
                                   '-Ddaisy.rangeMethod=' + os.environ.get('DAISY_RANGE', 'affine'),
                                   *([f"-Ddaisy.kofn={os.environ['DAISY_KOFN']}"] if os.environ.get('DAISY_KOFN') else []),   # E47
                                   *(['-Ddaisy.printRanges=true'] if getattr(self, 'ranges', False) else []),   # E50: fixed-point widths
                                   '-cp', CP, 'daisy.tools.AllocRunner', f'{P}/daisy/SpiralFFT{N}_{tag}.scala'],
                                  cwd=D, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        while 'READY' not in self.p.stdout.readline(): pass  # wait until Daisy has parsed the program
        self.cache = {}; self.rcache = {}                    # rcache (E50): key -> {variable: max |value| + error}
    def bits_of(self, cfg, v):                               # the precision name of variable v under cfg
        k, l = self.kind[v]
        if k == 'input': return 'FloatBits23rne'             # the samples: 23 fraction bits, exact
        if k == 'twiddle': return f"FloatBits{cfg['t'][l]}rne"   # ROM twiddles: rounded to nearest
        return f"FloatBits{cfg['m'][l]}{self.mode}"
    def key(self, cfg): return tuple(cfg['m'][l] for l in self.layers) + tuple(cfg['t'][l] for l in self.tw_layers)
    def eval(self, cfg):
        """Daisy's proven worst-case bound of each output (float, vs the true DFT) and the worst of them."""
        k = self.key(cfg)
        if k in self.cache: return self.cache[k]
        text = '\n'.join(f'{fn} = {{\n' + '\n'.join(f'  {v}: {self.bits_of(cfg, v)}' for v in vs) + '\n}' for fn, vs in self.fvars.items())
        f = f"{P}/daisy/alloc_tmp/fft{self.N}_{self.tag}_{self.mode}_{os.getpid()}_{hashlib.md5(str(k).encode()).hexdigest()[:12]}.txt"
        open(f, 'w').write(text + '\n')
        self.p.stdin.write(f + '\n'); self.p.stdin.flush()
        line = ''
        while not (line.startswith('RESULT') or line.startswith('ERROR')):   # skip Daisy's own report lines
            line = self.p.stdout.readline()
            if not line: raise RuntimeError('Daisy exited')
            line = line.strip()
            if line.startswith('RANGES'):                    # E50: proven max |value| (+ error) of every let-bound value
                self.rcache[k] = {kv.split('=')[0]: Fraction(kv.split('=')[1]) for kv in line.split()[1:]}
        if line.startswith('ERROR'): raise RuntimeError(line)
        b = {kv.split('=')[0]: float(Fraction(kv.split('=')[1]) + self.tw_term) for kv in line.split()[2:]}
        os.remove(f)
        r = (b, max(b[f] for f in self.band)); self.cache[k] = r; return r
    def cost(self, cfg):                                     # total bits of unit results + stored twiddle words
        return sum(self.n_units[l] * (1 + EXP + cfg['m'][l]) for l in self.layers) + \
               sum(self.n_words[l] * (1 + EXP + cfg['t'][l]) for l in self.tw_layers)
    def uniform(self, b): return {'m': {l: b for l in self.layers}, 't': {l: b for l in self.tw_layers}}
    def close(self): self.p.stdin.close(); self.p.wait()
