"""make_figs.py : the figures of paper/main.tex, drawn from the result files of the 1 kHz tolerance study (E64 / E65).
Writes paper/figs/*.pdf. Text and axes are black; one colour per rounding rule, the same in every figure.
Usage: python3 paper/make_figs.py"""
import os, json, glob, collections                                       # standard library
import numpy as np                                                       # numerics
import matplotlib; matplotlib.use('Agg')                                 # no display
import matplotlib.pyplot as plt                                          # plotting
from scipy.signal import firwin, freqz, resample_poly                    # the resampling filter
import h5py                                                              # recordings
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); K = f'{R}/precision/k1'; OUT = f'{R}/paper/figs'   # repository root (the folder above paper/)
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'text.color': 'black', 'axes.labelcolor': 'black', 'xtick.color': 'black',
                     'ytick.color': 'black', 'axes.edgecolor': 'black', 'font.family': 'serif', 'pdf.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.4})
RULE = {'rne': ('Rounding', '#2a6fdb'), 'trunc': ('Truncation', '#e07b00'), 'spiral': ('SPIRAL', '#1a9e5a')}   # name, colour
VAR = {'strict': ('Strict', '-'), 'practical': ('Practical', '--')}
NS = (8, 16, 32)
TOL = {v: {n: json.load(open(f'{K}/tol_{v}_{n}.json')) for n in NS} for v in VAR}
SRCH = {v: {n: json.load(open(f'{K}/ann_{n}_{TOL[v][n]["pick"]}_{v}.json')) for n in NS} for v in VAR}
SLIDES = os.environ.get('SLIDES') == '1'                                # slide versions: Calibri-metric font, larger text, PNG
if SLIDES:
    OUT = f'{R}/paper/slide_figs'; os.makedirs(OUT, exist_ok=True)
    plt.rcParams.update({k: v * 1.35 for k, v in plt.rcParams.items() if k in ('font.size', 'axes.titlesize', 'axes.labelsize',
                         'legend.fontsize', 'xtick.labelsize', 'ytick.labelsize')})
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Carlito', 'Calibri', 'DejaVu Sans']})
def save(fig, name):
    if SLIDES: fig.savefig(f'{OUT}/{name}.png', bbox_inches='tight', dpi=220)
    else: fig.savefig(f'{OUT}/{name}.pdf', bbox_inches='tight')
    plt.close(fig); print('wrote', name)

# ---------------------------------------------------------------- 1 resampling: filter response and an example trace
if os.path.exists(f'{R}/precision/raw/raw_0.h5'):                  # needs the recordings (not used in the report)
    h = firwin(641, 1 / 32, window=('kaiser', 5.0))                          # resample_poly's filter for 32 kHz -> 1 kHz
    w, H = freqz(h, worN=2 ** 16, fs=32000); A = 20 * np.log10(np.abs(H) + 1e-12)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.0), gridspec_kw={'width_ratios': [1, 1.25]})
    ax[0].plot(w, A, color='black', lw=1.1)
    ax[0].axvspan(0, 140, color='#2a6fdb', alpha=0.15, lw=0, label='0–140 Hz band')
    for j in (1, 2):                                                          # bands that would alias into 0-140 Hz
        ax[0].axvspan(1000 * j - 140, 1000 * j + 140, color='#c0392b', alpha=0.12, lw=0, label='aliases into band' if j == 1 else None)
    ax[0].axvline(500, color='black', lw=0.7, ls=':'); ax[0].text(520, -104, 'new Nyquist 500 Hz', fontsize=6.5)
    ax[0].set_xlim(0, 2300); ax[0].set_ylim(-110, 8); ax[0].set_xlabel('Frequency (Hz)'); ax[0].set_ylabel('Gain (dB)')
    ax[0].set_title('(a) Anti-aliasing filter (641 taps, Kaiser β = 5)'); ax[0].legend(loc='upper right', frameon=True, framealpha=1, edgecolor='white')
    x = h5py.File(f'{R}/precision/raw/raw_0.h5', 'r')['recordings'][:, 0].astype(np.float64)
    y = resample_poly(x, 1, 32); t0, t1 = 2.0, 2.4                            # a 400 ms excerpt
    tr = np.arange(len(x)) / 32000; ty = np.arange(len(y)) / 1000
    sel = (tr >= t0) & (tr < t1); sely = (ty >= t0) & (ty < t1)
    ax[1].plot(1e3 * (tr[sel] - t0), x[sel], color='#9a9a9a', lw=0.6, label='raw, 32 kHz')
    ax[1].plot(1e3 * (ty[sely] - t0), y[sely], color='black', lw=1.2, label='resampled, 1 kHz')
    for v in (-215.5, 181.0): ax[1].axhline(v, color='#2a6fdb', lw=0.8, ls='--')
    ax[1].text(398, 186, 'FFT input range', ha='right', va='bottom', fontsize=6.5, color='#2a6fdb')
    ax[1].set_xlabel('Time (ms)'); ax[1].set_ylabel('Voltage (µV)'); ax[1].set_xlim(0, 400)
    ax[1].set_title('(b) One channel of a MEArec recording'); ax[1].legend(loc='lower right', frameon=False, ncol=2)
    save(fig, 'resample')

# ---------------------------------------------------------------- 2 which frequencies each kept bin sees
fig, ax = plt.subplots(1, 3, figsize=(7.0, 1.9), sharey=True)
f = np.linspace(0, 500, 2001); cols = ['black', '#2a6fdb', '#e07b00', '#1a9e5a', '#8e44ad']
for a, N in zip(ax, NS):
    n = np.arange(N); D = lambda fr: np.abs(np.exp(-2j * np.pi * np.outer(fr, n) / 1000).sum(1))   # Dirichlet kernel
    df = 1000 / N
    for k in range({8: 2, 16: 3, 32: 5}[N]):
        g = D(f) / N if k == 0 else np.sqrt(D(f - k * df) ** 2 + D(f + k * df) ** 2) / N   # real tone, rms over phase
        a.plot(f, g, color=cols[k], lw=1.1, label=f'X[{k}]')
    a.axvspan(0, 140, color='#2a6fdb', alpha=0.10, lw=0)
    a.set_title(f'FFT{N} (Δf = {df:g} Hz)'); a.set_xlim(0, 500); a.set_xlabel('Tone frequency (Hz)')
ax[0].set_ylabel('Relative gain')
fig.legend(*ax[2].get_legend_handles_labels(), frameon=False, ncol=5, loc='upper center', bbox_to_anchor=(0.5, 1.08))
save(fig, 'bins')

# ---------------------------------------------------------------- 3 fraction-bit sweep
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=True)
for a, N in zip(ax, NS):
    S = json.load(open(f'{K}/sweep_{N}.json'))
    for md, (nm, c) in RULE.items():
        ms = sorted(int(m) for m, r in S[md].items() if isinstance(r, dict))
        a.semilogy(ms, [max(S[md][str(m)].values()) for m in ms], color=c, label=nm, marker='o', ms=2.2)
        for v, (vn, ls) in VAR.items():                                  # each rule's chosen width
            m = TOL[v][N]['rules'][md]['m']; a.plot(m, max(S[md][str(m)].values()), 'o', mfc='white', mec=c, ms=5, mew=1.1)
    for v, (vn, ls) in VAR.items():
        a.axhline(TOL[v][N]['tol'], color='black', lw=0.9, ls=ls)
        a.text(39.5, TOL[v][N]['tol'] * (1.5 if v == 'practical' else 0.45), f'{vn} {TOL[v][N]["tol"]:.3g}', fontsize=6.5, ha='right', va='center')
    a.set_xlim(4, 40); a.set_ylim(1e-6, 1e4); a.set_xlabel('Fraction bits m (every unit)'); a.set_title(f'FFT{N}')
ax[0].set_ylabel('Proven worst-case error')
fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.12))   # above the panels
save(fig, 'frac')

# ---------------------------------------------------------------- 4 exponent sweep
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.0), sharey=False)
for a, N in zip(ax, NS):
    for v, (vn, ls) in VAR.items():
        for md, (nm, c) in RULE.items():
            ex = TOL[v][N]['rules'][md]['exp']; es = [e for e in range(8, 2, -1) if ex[str(e)] != 'overflow']
            a.plot(es, [ex[str(e)] for e in es], color=c, ls=ls, marker='o', ms=2.5,
                   label=f'{nm}, {vn.lower()}' if N == 8 else None)
        a.axhline(TOL[v][N]['tol'], color='black', lw=0.8, ls=ls)
    a.axvspan(2.5, 4.5, color='#c0392b', alpha=0.12, lw=0); a.text(3.5, a.get_ylim()[1] * 0.9 if False else 0, '', fontsize=6)
    a.set_xlim(8.3, 2.7); a.set_xticks(range(8, 2, -1)); a.set_xlabel('Exponent bits e'); a.set_title(f'FFT{N}')
    a.text(3.6, 0.5, 'overflow', transform=a.get_xaxis_transform(), ha='center', rotation=90, fontsize=6.5, color='#c0392b')
ax[0].set_ylabel('Proven worst-case error')
fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=6, loc='upper center', bbox_to_anchor=(0.5, 1.10), fontsize=6.5)
save(fig, 'exp')
if SLIDES:                                                               # FFT8 alone, for the slides
    fig, a = plt.subplots(figsize=(4.6, 2.9))
    for v, (vn, ls) in VAR.items():
        for md, (nm, c) in RULE.items():
            ex = TOL[v][8]['rules'][md]['exp']; es = [e for e in range(8, 2, -1) if ex[str(e)] != 'overflow']
            wide = md == 'rne'                                          # rounding drawn wide underneath: truncation coincides with it
            a.plot(es, [ex[str(e)] for e in es], color=c, ls=ls, marker='o', ms=7 if wide else 3.5, lw=4 if wide else 1.4,
                   zorder=1 if wide else 2, label=f'{nm}, {vn.lower()}')
        a.axhline(TOL[v][8]['tol'], color='black', lw=0.8, ls=ls)
        a.text(7.9, TOL[v][8]['tol'], f'{vn} tolerance', va='bottom', ha='left')
    a.axvspan(2.5, 4.5, color='#c0392b', alpha=0.12, lw=0)
    a.text(3.5, 0.5, 'overflow', transform=a.get_xaxis_transform(), ha='center', rotation=90, color='#c0392b')
    a.set_xlim(8.3, 2.7); a.set_xticks(range(8, 2, -1)); a.set_xlabel('Exponent bits e'); a.set_ylabel('Proven worst-case error')
    a.legend(frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    save(fig, 'exp8')

# ---------------------------------------------------------------- 5 bits per design (both variants)
fig, axs = plt.subplots(2, 3, figsize=(7.0, 3.6))
for r, v in enumerate(VAR):
    for a, N in zip(axs[r], NS):
        T = TOL[v][N]; S = SRCH[v][N]; pk = T['pick']
        rows = [('Float32 (original)', T['float32'], '#9a9a9a')]
        for md, (nm, c) in RULE.items():
            rows.append((f'{nm}, full', T['rules'][md]['full'], c))
        for md, (nm, c) in RULE.items():
            rows.append((f'{nm}, band only', T['rules'][md]['band'], c))
        rows.append((f'{RULE[pk][0]}, after search', S['best']['cost'], RULE[pk][1]))
        best = min(range(1, len(rows)), key=lambda i: rows[i][1])
        y = np.arange(len(rows))[::-1]
        for i, (nm, b, c) in enumerate(rows):
            hatch = '////' if 'band' in nm else None
            a.barh(y[i], b, color=c if i == best or i == 0 else c, alpha=1.0 if i in (0, best) else 0.35, hatch=hatch,
                   edgecolor='white', lw=0)
            a.text(b + T['float32'] * 0.02, y[i], f'{b}' + (f'  (−{round(100 * (1 - b / T["float32"]))}%)' if i == best else ''),
                   va='center', fontsize=6, fontweight='bold' if i == best else 'normal')
        a.set_yticks(y); a.set_yticklabels([nm for nm, _, _ in rows] if N == 8 else [])
        a.set_xlim(0, T['float32'] * 1.32); a.set_title(f'FFT{N}, {VAR[v][0].lower()} (τ = {T["tol"]:.3g})')
fig.supxlabel('Total bits (unit result registers and twiddle ROM words)', fontsize=8)
fig.tight_layout(); save(fig, 'bars')

# ---------------------------------------------------------------- 6 fraction bits per stage after search
A = {N: json.load(open(f'{R}/precision/best/best_{N}_rne_full_obs.json')) for N in NS}
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.0), sharey=False)
for a, N in zip(ax, NS):
    for v, (vn, ls) in VAR.items():
        S = SRCH[v][N]; st = collections.defaultdict(list)
        for (kd, u), m in zip(S['vars'], S['best']['x']): st['ROM' if kd == 'w' else A[N]['unit_layer'][u]].append(m)
        L = sorted(k for k in st if k != 'ROM') + ['ROM']; xs = np.arange(len(L)); m0 = S['uniform']['x'][0]
        c = '#2a6fdb' if v == 'strict' else '#e07b00'
        a.fill_between(xs, [min(st[l]) for l in L], [max(st[l]) for l in L], step='mid', color=c, alpha=0.25, lw=0)
        a.step(xs, [np.mean(st[l]) for l in L], where='mid', color=c, ls=ls, label=f'{vn}: searched (mean, min–max)')
        a.axhline(m0, color=c, lw=0.7, ls=':', label=f'{vn}: uniform m = {m0}')
    a.set_xticks(xs); a.set_xticklabels([str(l) if (l == 'ROM' or N < 32 or l % 2) else '' for l in L], fontsize=6); a.set_xlabel('Stage (graph depth)')
    a.set_title(f'FFT{N}')
ax[0].set_ylabel('Fraction bits')
fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.10), fontsize=6.5)
save(fig, 'stages')

# ---------------------------------------------------------------- 7 empirical errors vs proven bounds (when available)
if os.path.exists(f'{K}/simcheck_tol.json'):
    D = json.load(open(f'{K}/simcheck_tol.json'))['results']
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    lab = []; xs = np.arange(12)
    for i, (v, N, d) in enumerate([(v, N, d) for v in VAR for N in NS for d in ('band only', 'after search')]):
        r = next(r for r in D if r['variant'] == v and r['N'] == N and r['design'] == d)
        c = '#2a6fdb' if v == 'strict' else '#e07b00'
        ax.bar(i, r['worst_bound'], color=c, alpha=0.3, width=0.75, label=('proven bound' if i == 0 else None))
        ax.bar(i, r['worst_seen'], color=c, width=0.45, label=('largest seen' if i == 0 else None))
        ax.plot([i - 0.4, i + 0.4], [r['tol']] * 2, color='black', lw=0.9, label=('tolerance τ' if i == 0 else None))
        lab.append(f'{N}{"B" if d == "band only" else "S"}')
    ax.set_xticks(xs); ax.set_xticklabels(lab, fontsize=6); ax.set_yscale('log')
    ax.set_ylabel('Worst error over kept outputs'); ax.set_xlabel('FFT size, B = band only, S = after search')
    ax.text(2.5, 1.5, 'strict', ha='center', fontsize=7); ax.text(8.5, 1.5, 'practical', ha='center', fontsize=7)
    ax.set_ylim(2e-3, 3); ax.legend(frameon=False, fontsize=6, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.15))
    save(fig, 'simcheck')
