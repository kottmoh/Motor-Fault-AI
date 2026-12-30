import numpy as np
from src.simulator import make_motor, simulate, FS, N
from src.features import extract, power_spectrum
from run_pipeline import GROUPS, selective

def test_repeatability():
    motor=make_motor(99)
    a,sp,sev=simulate(motor,3,np.random.default_rng(100))
    b,sp2,sev2=simulate(motor,3,np.random.default_rng(100))
    assert a.shape==(3,N) and np.array_equal(a,b) and sp==sp2 and sev==sev2

def test_fft_peak():
    t=np.arange(N)/FS; f,p=power_spectrum(np.sin(2*np.pi*37*t))
    assert abs(f[p.argmax()]-37)<1e-9

def test_feature_shape_and_finiteness():
    motor=make_motor(11)
    for label in range(5):
        x,s,_=simulate(motor,label,np.random.default_rng(label))
        features,names=extract(x,s,motor.bpfo,motor.bpfi)
        assert len(features)==len(names)==56
        assert np.isfinite(features).all()

def test_group_isolation():
    groups=[set(v) for v in GROUPS.values()]
    assert sum(map(len,groups))==len(set.union(*groups))==80

def test_abstention():
    stat=selective(np.array([0,1]),np.array([[.95,.05],[.55,.45]]),.8)
    assert stat['coverage']==.5 and stat['accepted_accuracy']==1.
