"""Physics-inspired, tachometer-normalized DSP features."""
import numpy as np
from scipy import signal, stats
from .simulator import FS

SOS = signal.butter(4, [450, 1600], btype='bandpass', fs=FS, output='sos')


def power_spectrum(x, fs=FS):
    x = np.asarray(x, dtype=float)
    w = signal.windows.hann(x.size, sym=False)
    p = np.abs(np.fft.rfft((x-x.mean())*w))**2 / np.sum(w*w)
    return np.fft.rfftfreq(x.size, 1/fs), p


def band_fraction(f, p, center, half_width):
    total = p[1:].sum() + 1e-12
    return float(p[(f>=center-half_width)&(f<=center+half_width)].sum()/total)


def extract(x, shaft_hz, bpfo_order, bpfi_order):
    if x.shape[0] != 3 or shaft_hz <= 0:
        raise ValueError('expected three axes and positive shaft speed')
    out, names = [], []
    for axis, xx in zip(('x','y','z'), x):
        xx = xx.astype(float) - float(np.mean(xx))
        rms = np.sqrt(np.mean(xx**2))
        f,p = power_spectrum(xx)
        filtered = signal.sosfiltfilt(SOS,xx)
        env = np.abs(signal.hilbert(filtered))
        ef,ep = power_spectrum(env)
        values = {
            'rms': rms, 'peak': np.max(np.abs(xx)),
            'crest': np.max(np.abs(xx))/(rms+1e-12),
            'kurtosis': stats.kurtosis(xx, fisher=False, bias=False),
            'hf_rms': np.sqrt(np.mean(filtered**2)),
            'envelope_kurtosis': stats.kurtosis(env, fisher=False, bias=False),
            'spectral_centroid': np.sum(f*p)/(p.sum()+1e-12),
            'order_1':band_fraction(f,p,shaft_hz,max(2,.09*shaft_hz)),
            'order_2':band_fraction(f,p,2*shaft_hz,max(2,.12*shaft_hz)),
            'order_3':band_fraction(f,p,3*shaft_hz,max(2,.12*shaft_hz)),
        }
        for fault, order in [('bpfo',bpfo_order),('bpfi',bpfi_order)]:
            for h in (1,2,3):
                values[f'{fault}_env_h{h}'] = band_fraction(ef,ep,h*order*shaft_hz,max(3.,.05*h*order*shaft_hz))
            values[f'{fault}_sideband'] = sum(band_fraction(ef,ep,(order+side)*shaft_hz,max(3,.04*order*shaft_hz)) for side in (-1,1))
        for name,val in values.items():
            names.append(f'{axis}_{name}'); out.append(float(val))
    names.extend(['axial_radial_rms_ratio','radial_rms_ratio'])
    rms = np.sqrt(np.mean(x.astype(float)**2,axis=1))
    out.extend([float(rms[2]/(np.mean(rms[:2])+1e-12)),float(rms[0]/(rms[1]+1e-12))])
    return np.nan_to_num(np.array(out),nan=0.,posinf=0.,neginf=0.), names
