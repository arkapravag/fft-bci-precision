"""k1 ds_range.py (E64): resampled input range at fs = 1 kHz for every FFT size (32 kHz / 32). Adapted from b40 ds_range.py (E63): input range of the RESAMPLED recordings for the 40 Hz-bin setup (bins 0-3 cover 0-140 Hz: fs = 40 N, 320 / 640 / 1280 Hz, resample_poly 1/100, 1/50, 1/25). Copied from ds75/ds_range.py (E59). MEArec records at 32 kHz; each FFT
gets its own rate so that bin 1 sits at 75 Hz (the middle of 30-120 Hz): fs = 75 N, i.e. FFT8 600 Hz, FFT16 1200 Hz,
FFT32 2400 Hz. 32000 -> fs is the rational factor 3/160, 3/80, 3/40: scipy.signal.resample_poly (polyphase FIR, Kaiser
window beta 5, cutoff at the new Nyquist) per channel. Over all 768 raw recordings x 32 channels: min / max per rate.
Usage: python3 ds_range.py  ->  precision/ds75/ds_range.json"""
import glob, json, time                                                  # standard library
from multiprocessing import Pool                                         # files in parallel
import numpy as np, h5py                                                 # data
from scipy.signal import resample_poly                                   # polyphase resampler
P = __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__)))   # precision/ (the folder above this script)
FS = 32000                                                               # MEArec's rate (templates' own)
RATES = {8: (1, 32), 16: (1, 32), 32: (1, 32)}                          # N -> (up, down): fs = 1 kHz for every size (E64)
def one(f):
    """min / max of every resampled channel of one recording, per FFT size"""
    x = h5py.File(f, 'r')['recordings'][:].astype(np.float64)            # (samples, channels), uV
    r = {'file': f.split('/')[-1], 'raw': [float(x.min()), float(x.max())]}
    for n, (up, dn) in RATES.items():
        y = resample_poly(x, up, dn, axis=0)                             # anti-aliased resampling, per channel
        r[n] = [float(y.min()), float(y.max())]
    return r
if __name__ == '__main__':
    t0 = time.time(); files = sorted(glob.glob(f'{P}/raw/raw_*.h5'), key=lambda s: int(s.split('_')[-1][:-3]))
    with Pool(12) as p: res = p.map(one, files)
    out = {'fs_in': FS, 'files': len(res), 'rates': {}}
    for n, (up, dn) in RATES.items():
        lo, hi = min(r[n][0] for r in res), max(r[n][1] for r in res)
        out['rates'][n] = {'fs': FS * up / dn, 'up': up, 'down': dn, 'min': lo, 'max': hi,
                           'box': [float(np.floor((lo - 20) * 10) / 10), float(np.ceil((hi + 20) * 10) / 10)]}   # +-20 uV, 0.1 uV grid
        print(f'FFT{n}: fs {FS * up / dn:.0f} Hz, resampled range [{lo:.1f}, {hi:.1f}] uV -> box {out["rates"][n]["box"]}', flush=True)
    out['raw'] = [min(r['raw'][0] for r in res), max(r['raw'][1] for r in res)]
    out['per_file'] = res; print('raw 32 kHz range', out['raw'], f'{time.time() - t0:.0f}s')
    json.dump(out, open(f'{P}/k1/ds_range.json', 'w'), indent=1)
