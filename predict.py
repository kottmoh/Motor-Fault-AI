"""Predict a condition from one 4,096-row tri-axis vibration CSV, or simulate a demo."""
import argparse, json
from pathlib import Path
import joblib
import numpy as np
from src.simulator import make_motor,simulate,CLASSES,N
from src.features import extract

ROOT=Path(__file__).resolve().parent


def predict_window(x,shaft_hz,bpfo,bpfi,artifact):
    if x.shape!=(3,N) or not np.isfinite(x).all():
        raise ValueError(f'Expected finite acceleration values for three axes and {N} rows')
    if shaft_hz<=0 or bpfo<=0 or bpfi<=0:
        raise ValueError('Shaft frequency and bearing orders must be positive')
    features,names=extract(x,shaft_hz,bpfo,bpfi)
    if names!=artifact['feature_names']:
        raise ValueError('Feature schema mismatch')
    p=artifact['model'].predict_proba(features.reshape(1,-1))[0]
    i=int(np.argmax(p)); confidence=float(p[i]); accepted=confidence>=artifact['threshold']
    return {'prediction':artifact['classes'][i] if accepted else 'ABSTAIN',
            'top_class':artifact['classes'][i],'confidence':confidence,
            'confidence_threshold':float(artifact['threshold']),
            'probabilities':dict(zip(artifact['classes'],map(float,p))),
            'warning':'Trained and evaluated on synthetic vibration only; not a validated field diagnostic.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv',type=Path,help='CSV header: x,y,z; 4096 rows at 4096 Hz')
    parser.add_argument('--shaft-hz',type=float)
    parser.add_argument('--bpfo-order',type=float)
    parser.add_argument('--bpfi-order',type=float)
    parser.add_argument('--demo-class',choices=range(5),type=int,default=3)
    parser.add_argument('--seed',type=int,default=203)
    parser.add_argument('--shifted',action='store_true')
    args=parser.parse_args()
    # Load only the locally generated trusted artifact; joblib is pickle-based.
    artifact=joblib.load(ROOT/'results'/'model.joblib')
    if args.csv:
        if None in (args.shaft_hz,args.bpfo_order,args.bpfi_order): parser.error('CSV mode requires --shaft-hz, --bpfo-order and --bpfi-order')
        x=np.loadtxt(args.csv,delimiter=',',skiprows=1).T
        out=predict_window(x,args.shaft_hz,args.bpfo_order,args.bpfi_order,artifact)
    else:
        motor=make_motor(1001); x,speed,sev=simulate(motor,args.demo_class,np.random.default_rng(args.seed),shifted=args.shifted)
        out=predict_window(x,speed,motor.bpfo,motor.bpfi,artifact)
        out.update({'demo_true_condition':CLASSES[args.demo_class],'simulated_shaft_hz':speed,'simulated_severity':sev})
    print(json.dumps(out,indent=2))


if __name__=='__main__': main()

