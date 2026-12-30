"""Deterministic synthetic vibration benchmark; not field or laboratory measurements."""
from dataclasses import dataclass
import numpy as np
from scipy import signal

FS = 4096
N = 4096
CLASSES = ('Healthy', 'Imbalance', 'Misalignment', 'Outer-race fault', 'Inner-race fault')
AXES = ('Radial X', 'Radial Y', 'Axial Z')

@dataclass(frozen=True)
class Motor:
    ident: int
    resonant_hz: float
    damping: float
    balls: int
    diameter_ratio: float
    axis_gain: tuple
    background: float
    line_amplitude: float

    @property
    def bpfo(self):
        return self.balls / 2 * (1 - self.diameter_ratio)

    @property
    def bpfi(self):
        return self.balls / 2 * (1 + self.diameter_ratio)


def make_motor(ident, seed=77):
    rng = np.random.default_rng(np.random.SeedSequence([seed, ident]))
    return Motor(ident, rng.uniform(650, 1350), rng.uniform(0.035, 0.10),
                 int(rng.integers(8, 11)), rng.uniform(0.18, 0.30),
                 tuple(rng.uniform(0.70, 1.30, 3)), rng.uniform(0.10, 0.35),
                 rng.uniform(0.01, 0.12))


def oscillator(t, phase, order=1):
    return np.sin(order * phase + t)


def bearing_impacts(rng, n, fs, freq, resonance, damping, shaft_hz, inner):
    # Impulsive defect excitation of a damped mechanical resonance.
    impulse = np.zeros(n)
    event = rng.uniform(0, fs / freq)
    while event < n:
        i = int(round(event))
        if i < n:
            modulation = 1.0 + (0.55 * np.sin(2*np.pi*shaft_hz*i/fs) if inner else 0.0)
            impulse[i] = max(0.1, modulation) * rng.uniform(0.55, 1.45)
        event += fs / freq * rng.uniform(0.975, 1.025)
    t = np.arange(int(0.035 * fs)) / fs
    ring = np.exp(-2*np.pi*damping*resonance*t) * np.sin(2*np.pi*resonance*t)
    return signal.fftconvolve(impulse, ring, mode='full')[:n]


def simulate(motor, label, rng, shifted=False, severity=None):
    """Return acceleration in simulated g units, speed, and fault severity.

    The shifted domain changes speed, noise, resonance, and occasional impulsive
    disturbances, not class labels. Speed and bearing geometry are known inputs.
    """
    if not 0 <= label < len(CLASSES):
        raise ValueError('unknown class')
    speed = rng.uniform(16, 56) if shifted else rng.uniform(24, 48)
    load = rng.uniform(0.45, 1.25)
    sev = 0.0 if label == 0 else (rng.uniform(0.20, 1.0) if severity is None else float(severity))
    t = np.arange(N) / FS
    phase = 2*np.pi*speed*t + rng.uniform(0, 2*np.pi)
    # Every class has ordinary shaft-order components and electromagnetic hum.
    base = np.empty((3, N))
    for a in range(3):
        p = rng.uniform(0, 2*np.pi)
        base[a] = (motor.background*load*rng.uniform(0.6,1.4)*np.sin(phase+p)
                   + rng.uniform(.025,.12)*np.sin(2*phase+p)
                   + rng.uniform(.015,.055)*np.sin(3*phase+p)
                   + motor.line_amplitude*np.sin(2*np.pi*60*t + p)
                   + .04*np.sin(2*np.pi*120*t + p))
        # Colored low-frequency mechanical noise plus sensor white noise.
        c = signal.lfilter([1], [1,-0.78], rng.normal(0,0.035,N))
        base[a] += c + rng.normal(0, rng.uniform(.05,.15)*(1.7 if shifted else 1.0), N)
    # Cross nuisance: small random imbalance/misalignment in all classes.
    base += rng.uniform(0,.10) * np.array([1,.7,.3])[:,None] * np.sin(phase)[None,:]
    base += rng.uniform(0,.08) * np.array([.4,.5,1])[:,None] * np.sin(2*phase)[None,:]
    if label == 1:
        amp = sev*load*rng.uniform(.42,1.10)
        base += amp*np.array([1,.72,.20])[:,None]*np.sin(phase+rng.uniform(0,6.28))[None,:]
    elif label == 2:
        amp = sev*load*rng.uniform(.32,.90)
        base += amp*np.array([.45,.62,1.25])[:,None]*np.sin(2*phase+rng.uniform(0,6.28))[None,:]
        base += .22*amp*np.array([.5,.4,1])[:,None]*np.sin(3*phase)[None,:]
    elif label in (3,4):
        order = motor.bpfo if label == 3 else motor.bpfi
        impact = bearing_impacts(rng, N, FS, speed*order,
                                 motor.resonant_hz*(rng.uniform(.80,1.25) if shifted else 1),
                                 motor.damping, speed, label == 4)
        weights = np.array([1.,.75,.35]) if label == 3 else np.array([.8,1.,.45])
        base += sev*load*rng.uniform(.7,1.9)*weights[:,None]*impact[None,:]
    if shifted:
        # Nuisance transients, independent of the underlying condition.
        for _ in range(int(rng.integers(0,5))):
            j = int(rng.integers(0,N-32))
            base[:,j:j+32] += rng.normal(0,.35, (3,32))*np.exp(-np.arange(32)/6)
    base *= np.asarray(motor.axis_gain)[:,None]
    return base.astype(np.float32), float(speed), sev
