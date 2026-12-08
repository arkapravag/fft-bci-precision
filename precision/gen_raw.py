"""gen_raw.py : MEArec recordings WITHOUT the 300-6000 Hz bandpass, for the 30-120 Hz precision experiments.
MEArec's default filter (3rd-order Butterworth 300-6000 Hz, filtfilt) removes the 30-120 Hz band almost entirely
(6e-5 of the power is left in the existing recordings), so these keep the raw signal: spikes from the same
130-template bank plus noise. Settings are drawn exactly like MEArec_vs_daisy/mearec_fft_pipeline.py (same ranges,
same scheme), at fs = 32 kHz (the templates' own rate, dt = 0.03125 ms), 32 channels (Neuronexus-32).
Usage: <mearec venv python> gen_raw.py COUNT DURATION_S   ->  precision/raw/raw_<i>.h5 (+ .json with the settings)"""
import sys, os, json                                           # standard library
from pathlib import Path                                       # paths
import numpy as np                                             # settings draw
import MEArec as mr                                            # the simulator
HERE = Path(__file__).resolve().parent
TEMPLATES = Path(os.environ.get('MEAREC_TEMPLATES', HERE.parent / 'data' / 'templates.h5'))   # the 130-template bank (data/templates.h5)
FS_HZ, JOBS = 32000.0, 14                                      # the templates' rate; parallel jobs
RANDOM_SETTINGS = {                                            # identical to mearec_fft_pipeline.py
    "n_exc": (2, 8), "n_inh": (1, 4), "f_exc": (1.0, 10.0), "f_inh": (5.0, 30.0),
    "process": ["poisson", "gamma"], "min_amp": (30.0, 60.0), "noise_level": (5.0, 20.0),
    "noise_mode": ["uncorrelated", "distance-correlated"], "noise_color": [False, True],
    "modulation": ["none", "template", "electrode"], "bursting": [False, False, True]}
def random_settings(rng):                                      # same drawing rule as the pipeline
    def pick(v):
        if isinstance(v, list): return v[rng.integers(len(v))]
        if isinstance(v[0], int): return int(rng.integers(v[0], v[1] + 1))
        return round(float(rng.uniform(*v)), 3)
    s = {k: pick(v) for k, v in RANDOM_SETTINGS.items()}; s['seed'] = int(rng.integers(2**31 - 4)); return s
COUNT, DUR = int(sys.argv[1]), float(sys.argv[2])
os.makedirs(HERE / 'raw', exist_ok=True)
rng = np.random.default_rng(3012)                              # reproducible draws
i = 0
while i < COUNT:
    path = HERE / 'raw' / f'raw_{i}.h5'
    s = random_settings(rng)
    if path.exists(): i += 1; continue
    p = mr.get_default_recordings_params()
    p['spiketrains'].update(duration=DUR, t_start=0, n_exc=s['n_exc'], n_inh=s['n_inh'], f_exc=s['f_exc'], f_inh=s['f_inh'], process=s['process'])
    p['templates'].update(min_amp=s['min_amp'])
    p['recordings'].update(fs=FS_HZ, dtype='float32', drifting=False, filter=False,          # <- no bandpass
                           chunk_duration=min(10.0, DUR), noise_level=s['noise_level'], noise_mode=s['noise_mode'],
                           noise_color=s['noise_color'], modulation=s['modulation'], bursting=s['bursting'],
                           n_bursting=max(1, s['n_exc'] // 2) if s['bursting'] else None)
    p['seeds'] = dict(spiketrains=s['seed'], templates=s['seed'] + 1, convolution=s['seed'] + 2, noise=s['seed'] + 3)
    try:
        g = mr.gen_recordings(templates=str(TEMPLATES), params=p, n_jobs=JOBS, tmp_mode='memmap', tmp_folder=str(HERE / 'raw_work'), verbose=False)
    except Exception as e:                                     # MEArec rejects some draws (too few neurons): redraw
        print('rejected draw:', e, flush=True); continue
    mr.save_recording_generator(g, filename=str(path), include_spike_traces=False)
    json.dump(s, open(HERE / 'raw' / f'raw_{i}.json', 'w')); print(path.name, s, flush=True); i += 1
