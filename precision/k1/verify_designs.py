"""verify_designs.py: re-proves every reported design with the patched Daisy and checks it against its tolerance.
For each FFT size (8, 16, 32), tolerance variant (strict, practical) and search result file k1/ann_<N>_<rule>_<variant>.json,
the uniform band-only design and the final searched design are given to Daisy again; the script prints the bit cost, the
proven worst-case error of the kept outputs and the tolerance, and fails if a bound exceeds its tolerance or differs from
the stored one. This is the fast check of the results in the report (a few minutes; no recordings needed).
Usage: python3 precision/k1/verify_designs.py  ->  prints a table, exit code 1 on any failure"""
import os, sys, json, glob, subprocess                                   # standard library
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # precision/
CHILD = r'''
import os, sys, json
sys.path.insert(0, os.path.join(os.environ['P'], 'ds75'))
import ann_common as a                                                   # design space of this (N, rule, variant)
S = json.load(open(os.environ['F']))                                     # the search result file
o = a.oracle(); out = {}
for name, d in (('uniform', S['uniform']), ('final', S['best'])):
    b, v = a.bound(o, d['x'])                                            # worst bound and per-output bounds, proven now
    out[name] = {'cost': a.cost(d['x']), 'bound': b, 'stored': max(d['bounds'])}
o.close(); print(json.dumps(out))
'''
bad = 0
print(f"{'FFT':>4} {'rule':6} {'variant':9} {'design':8} {'bits':>5} {'bound uV':>9} {'tol uV':>7}  ok")
for f in sorted(glob.glob(f'{P}/k1/ann_*_*_*.json'), key=lambda s: (int(s.split('_')[-3]), s)):
    N, rule, var = os.path.basename(f)[4:-5].split('_')                  # ann_<N>_<rule>_<variant>.json
    T = json.load(open(f'{P}/k1/tol_{var}_{N}.json'))                    # tolerance and uniform widths of this variant
    env = dict(os.environ, P=P, F=f, ANN_SET='k1', ANN_VARIANT=var, ANN_TOL=str(T['tol']), ANN_N=N, ANN_MODE=rule)
    p = subprocess.run([sys.executable, '-c', CHILD], env=env, capture_output=True, text=True)   # one Daisy process per file
    if p.returncode: print(p.stderr[-2000:]); sys.exit(f'Daisy check failed for {f}')
    r = json.loads(p.stdout.strip().splitlines()[-1])
    for name, d in r.items():
        ok = d['bound'] <= T['tol'] and abs(d['bound'] - d['stored']) <= 1e-9 * max(1.0, d['stored'])
        bad += not ok
        print(f"{N:>4} {rule:6} {var:9} {name:8} {d['cost']:5d} {d['bound']:9.5f} {T['tol']:7.4f}  {'yes' if ok else 'NO'}", flush=True)
print('all designs verified' if not bad else f'{bad} FAILED'); sys.exit(1 if bad else 0)
