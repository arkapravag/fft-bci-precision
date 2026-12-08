"""graph.py DIR : recover the dataflow graph of an N-point core (DIR from setup.py) by bit-exact value matching.
Two random frames are simulated with a full VCD; for every FP unit (addNNNN, subNNNN, mNNNN) and every cycle where its
operands differ between the two frames (its data cycles), each operand is traced to: a frame input word, the output of an
earlier unit beat, or a twiddle constant (multiplier port a). Ambiguities (copies through x1 / -0 / +0) are resolved by:
direct RTL wire > latest producer whose output is ready by the consuming cycle; candidates must agree on both frames.
Writes DIR/graph.json: {graph: {'unit#beat.a': src, ...}, outputs: {'X[k].re': src}, cycles: {unit: [cycles]}, latency}."""
# Idea in one paragraph: SPIRAL's Verilog reuses each adder/multiplier for several data values (one per "beat"),
# routed through RAMs and muxes, so the math is not readable from the source. Instead we watch the simulation:
# every value that appears on a unit's input port must have come from somewhere: an input word, an earlier unit's
# output, or a constant. Floats are 32-bit and random inputs make every intermediate value practically unique, so
# matching bit patterns identifies the source. Doing it on two different random frames rules out coincidences.
# The result is the list of operations "op = a (+,-,x) b" that upper.py, lower.py and check_upper_z3.py analyse.
# (That this recovered graph really is what the hardware computes for ALL inputs is proved separately: route.py.)
import sys, re, json, os, random, subprocess
from common import *
D = sys.argv[1]; T = json.load(open(f'{D}/timing.json')); N, B = T['N'], T['beats']   # timing.json: from setup.py
LAT = {'add': 11, 'sub': 11, 'm': 8}                    # pipeline depth of each unit kind (adder/subtractor 11, multiplier 8)
kind = lambda u: re.match(r'[a-z]+', u).group()         # 'add1234' -> 'add', 'm56' -> 'm'
def sim(seed):
    # one random frame (2N words uniform in [-200,300]), simulated alone with a full waveform dump, saved as g<seed>.vcd
    r = random.Random(seed); fr = [f2w(r.uniform(-200, 300)) for _ in range(2 * N)]
    write_hex(f'{D}/g{seed}.hex', [fr]); run_icarus(D, f'g{seed}.hex', 1, vcd=True); os.replace(f'{D}/w.vcd', f'{D}/g{seed}.vcd'); return fr
def load(fn):
    # minimal VCD reader. Returns hist[cycle] = {(unit, port): value, ('tb','Y0'): value, ...} sampled at each time step.
    ids, scope, cur, hist = {}, [], {}, {}   # ids: VCD short id -> [(instance, signal)]; scope: current module path
    for line in open(fn):
        w = line.split()
        if not w: continue
        if w[0] == '$scope': scope.append(w[2])          # entering a module instance
        elif w[0] == '$upscope': scope.pop()             # leaving it
        elif w[0] == '$var':
            # "$var wire 32 <id> <name> ..." : remember the ids of every FP unit's a, b, out ports
            inst, name = (scope[-1] if scope else ''), w[4]
            if re.fullmatch(r'(add|sub|m)\d+', inst) and name in ('a', 'b', 'out'): ids.setdefault(w[3], []).append((inst, name))
            # and, in the testbench (top scope), the cycle counter and the 4 output lanes
            if len(scope) == 1 and name in ('cycle', 'Y0', 'Y1', 'Y2', 'Y3'): ids.setdefault(w[3], []).append(('tb', name))
        elif w[0][0] == '#':
            # "#<time>": a new time step begins; snapshot all current values under the current cycle number
            if 'cyc' in cur: hist[cur['cyc']] = dict(cur)
        else:
            # a value change: "b0101... <id>" for vectors, or "1<id>" / "0<id>" for single bits
            val, i = (w[0][1:], w[1]) if w[0][0] == 'b' else (w[0][0], w[0][1:])
            for k in ids.get(i, []):
                v = int(val, 2) if not set(val) & set('xz') else None   # unknown (x/z) bits -> None
                if k == ('tb', 'cycle'): cur['cyc'] = v
                else: cur[k] = v
    if 'cyc' in cur: hist[cur['cyc']] = dict(cur)    # last snapshot
    return hist
fr1, fr2 = sim(1), sim(2)                            # two independent random frames
h1, h2 = load(f'{D}/g1.vcd'), load(f'{D}/g2.vcd')
units = sorted({k[0] for c in h1.values() for k in c if isinstance(k, tuple) and k[0] != 'tb'})   # every FP unit instance
cyc = {}
for u in units:
    # a unit's "data cycles" are those where its operands differ between the two frames (otherwise it is idle / constant)
    cs = [c for c in sorted(h1) if c in h2 and any(h1[c].get((u, o)) != h2[c].get((u, o)) for o in 'ab')]
    cyc[u] = cs
    assert cs == list(range(cs[0], cs[0] + len(cs))) and len(cs) == B, (u, cs)     # one contiguous burst of N/2 beats
src = open(f'{D}/dut.v').read(); inst = {}
# from the Verilog text, for each unit instance: which wire feeds port a, port b, which wire is its output, and in which module
for m in re.finditer(r'(addfp32|subfp32|multfp32fp32)\s+(\w+)\(\.a\((\w+)\), \.b\((\w+)\), \.clk\(clk\), \.out\((\w+)\)', src):
    inst[m.group(2)] = dict(a=m.group(3), b=m.group(4), out=m.group(5), mod=src.rfind('\nmodule ', 0, m.start()))
outwire = {(d['mod'], d['out']): u for u, d in inst.items() if u in cyc}   # (module, wire) -> unit that drives that wire
def producers(h, fr):
    # value -> every place it was produced: ('in', i) = input word i; ('op', u, j) = unit u's output for beat j
    prod = {}
    for i, wd in enumerate(fr): prod.setdefault(wd, []).append(('in', i))
    for u in units:
        # unit u's beat j starts at cycle cyc[u][j]; its result appears LAT cycles later on 'out'
        for j, c in enumerate(cyc[u]): prod.setdefault(h[c + LAT[kind(u)]][(u, 'out')], []).append(('op', u, j))
    return prod
P1, P2 = producers(h1, fr1), producers(h2, fr2)
ready = lambda s: cyc[s[1]][s[2]] + LAT[kind(s[1])]   # cycle at which producer s's result is available
G = {}                                                  # the graph: 'unit#beat.port' -> source
for u in units:
    for j, t in enumerate(cyc[u]):                      # beat j of unit u, consumed at cycle t
        for o in 'ab':
            v1, v2 = h1[t][(u, o)], h2[t][(u, o)]       # the operand value in frame 1 and in frame 2
            if u.startswith('m') and o == 'a':
                # multiplier port a carries the twiddle from a ROM: must be identical in both frames
                assert v1 == v2, (u, j, 'twiddle differs between frames'); G[f'{u}#{j}.a'] = ['twiddle', f'{v1:08x}']; continue
            w = inst[u][o]                              # the wire name feeding this port
            if (inst[u]['mod'], w) in outwire:
                # the port is wired directly to another unit's output: that unit, at the beat that finished exactly now
                p = outwire[(inst[u]['mod'], w)]; jj = [i for i, c in enumerate(cyc[p]) if c + LAT[kind(p)] == t]
                assert len(jj) == 1, (u, j, o, p); G[f'{u}#{j}.{o}'] = ['op', p, jj[0]]; continue
            # otherwise the value went through RAM/registers: find sources that produced this value in BOTH frames
            c1 = [tuple(s) for s in P1.get(v1, [])]; c2 = [tuple(s) for s in P2.get(v2, [])]
            cand = [s for s in c1 if s in c2]
            # input words; and unit outputs that were already available at cycle t (a value cannot come from the future)
            ins = [s for s in cand if s[0] == 'in']; ops = [s for s in cand if s[0] == 'op' and ready(s) <= t]
            if ins and not ops: G[f'{u}#{j}.{o}'] = list(ins[0]); continue
            assert ops, (u, j, o, 'no producer', cand)
            # several units can output the same value (x1 multiply, adding 0 copies a value): take the latest one
            G[f'{u}#{j}.{o}'] = list(max(ops, key=ready))
nm = names(N); outs = {}
for j in range(B):                                      # each output beat
    for lane in range(4):                               # each of the 4 output words of that beat
        c = T['first_output_cycle'] + j
        v1, v2 = h1[c][('tb', f'Y{lane}')], h2[c][('tb', f'Y{lane}')]
        # which unit output (the same one in both frames) is this output word
        cand = [tuple(s) for s in P1.get(v1, []) if tuple(s) in [tuple(q) for q in P2.get(v2, [])] and s[0] == 'op']
        assert cand, ('output', j, lane); outs[nm[4 * j + lane]] = list(max(cand, key=ready))
json.dump({'graph': G, 'outputs': outs, 'cycles': cyc, 'latency': LAT, 'N': N}, open(f'{D}/graph.json', 'w'), indent=1)
tw = sorted({v[1] for k, v in G.items() if v[0] == 'twiddle'})   # the distinct twiddle words used
print(f'N={N}: {len(units)} units x {B} beats = {len(units) * B} ops; twiddles {tw}')
