"""Train, validate, and evaluate a reproducible synthetic motor-fault benchmark."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
import json, csv, platform, warnings
from pathlib import Path
import numpy as np
import scipy, sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             confusion_matrix, classification_report, log_loss)
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
import joblib
from src.simulator import make_motor, simulate, CLASSES, FS, N
from src.features import extract, power_spectrum
from src.report import make_report

ROOT = Path(__file__).resolve().parent
SEED = 3103
GROUPS = {'train':range(0,40),'validation':range(40,50),
          'test':range(50,65),'shifted_test':range(65,80)}
PER_CLASS = 8


def build_dataset():
    X,y,meta,examples=[],[],[],[]
    for split,ids in GROUPS.items():
        for mid in ids:
            motor=make_motor(mid)
            for label in range(len(CLASSES)):
                for repeat in range(PER_CLASS):
                    rng=np.random.default_rng(np.random.SeedSequence([SEED,mid,label,repeat]))
                    a,speed,severity=simulate(motor,label,rng,shifted=split=='shifted_test')
                    z,names=extract(a,speed,motor.bpfo,motor.bpfi)
                    X.append(z); y.append(label)
                    meta.append({'split':split,'motor_id':mid,'label':label,'shaft_hz':speed,'severity':severity})
                    if split in ('test','shifted_test') and mid==ids.start and repeat==0:
                        f,p=power_spectrum(a[0]); keep=f<=600
                        examples.append({'split':split,'actual':label,'feature':z,
                                         'shaft_hz':speed,'severity':severity,
                                         'time':(np.arange(N//4)/FS).round(6).tolist(),
                                         'wave':a[:,:N//4].round(5).tolist(),
                                         'hz':f[keep].tolist(),'spectrum':np.sqrt(p[keep]).round(6).tolist()})
        print(f'{split}: {len(ids)} independent motors, {len(ids)*len(CLASSES)*PER_CLASS} windows',flush=True)
    return np.asarray(X), np.asarray(y), meta, names, examples


def summarize(y, p):
    pred=p.argmax(axis=1)
    return {'n':int(len(y)),'accuracy':float(accuracy_score(y,pred)),
            'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
            'macro_f1':float(f1_score(y,pred,average='macro')),
            'log_loss':float(log_loss(y,p,labels=list(range(len(CLASSES))))),
            'confusion':confusion_matrix(y,pred,labels=list(range(len(CLASSES)))).tolist(),
            'per_class':classification_report(y,pred,labels=list(range(len(CLASSES))),
                target_names=CLASSES,output_dict=True,zero_division=0)}


def selective(y,p,threshold):
    confidence=p.max(axis=1); accepted=confidence>=threshold
    return {'coverage':float(accepted.mean()),'accepted':int(accepted.sum()),
            'accepted_accuracy':float((p.argmax(axis=1)[accepted]==y[accepted]).mean()) if accepted.any() else None}


def main():
    results=ROOT/'results'; results.mkdir(exist_ok=True)
    print('Generating synthetic vibration and extracting physics-informed FFT/envelope features...',flush=True)
    X,y,meta,names,examples=build_dataset()
    split_names=np.array([r['split'] for r in meta]); idx={s:split_names==s for s in GROUPS}
    assert len(set(m for ids in GROUPS.values() for m in ids))==sum(map(len,GROUPS.values()))
    models={
        'Logistic regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=600,random_state=SEED)),
        'Random forest':RandomForestClassifier(n_estimators=180,min_samples_leaf=2,max_features='sqrt',random_state=SEED,n_jobs=2),
        'Neural network (MLP)':make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(96,48),alpha=.003,
                    batch_size=64,learning_rate_init=.0015,max_iter=180,random_state=SEED,early_stopping=False,tol=1e-4))}
    trained={}; scores={}
    for name,model in models.items():
        print(f'Training {name}...',flush=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning)
            model.fit(X[idx['train']],y[idx['train']])
        trained[name]=model
        scores[name]={s:summarize(y[idx[s]],model.predict_proba(X[idx[s]])) for s in ('validation','test','shifted_test')}
        scores[name]['training_warnings']=[str(w.message) for w in caught]
        print(f"  Val macro-F1 {scores[name]['validation']['macro_f1']:.3f}; normal test {scores[name]['test']['macro_f1']:.3f}; shift {scores[name]['shifted_test']['macro_f1']:.3f}",flush=True)
    winner=max(scores,key=lambda n:scores[n]['validation']['macro_f1']); clf=trained[winner]
    val_p=clf.predict_proba(X[idx['validation']]); val_y=y[idx['validation']]
    # Pick the lowest threshold attaining 95% validation accepted accuracy with >=50% coverage.
    options=[(t,selective(val_y,val_p,t)) for t in np.arange(.20,.96,.025)]
    valid=[(t,stat) for t,stat in options if stat['coverage']>=.50 and stat['accepted_accuracy']>=.95]
    threshold=float(valid[0][0] if valid else .20)
    summary={'data_kind':'Synthetic engineering simulation (not measured vibration)',
             'seed':SEED,'sampling_hz':FS,'samples_per_window':N,'classes':list(CLASSES),
             'feature_count':len(names),'features':names,'motors':{s:len(ids) for s,ids in GROUPS.items()},
             'windows':{s:int(mask.sum()) for s,mask in idx.items()},'models':scores,
             'selected_model':winner,'selection_rule':'Highest validation macro-F1; test sets not used for model selection',
             'threshold':threshold,'threshold_rule':'Lowest validation confidence threshold with >=95% accepted accuracy and >=50% coverage, else 0.20',
             'selective':{s:selective(y[idx[s]],clf.predict_proba(X[idx[s]]),threshold) for s in ('validation','test','shifted_test')},
             'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'scikit_learn':sklearn.__version__}}
    # Use validation only for permutation ranking, no test-set tuning.
    perm=permutation_importance(clf,X[idx['validation']],val_y,n_repeats=4,random_state=SEED,scoring='f1_macro',n_jobs=1)
    top=np.argsort(perm.importances_mean)[::-1][:12]
    summary['feature_importance']=[{'feature':names[i],'mean':float(perm.importances_mean[i]),'std':float(perm.importances_std[i])} for i in top]
    probs={}
    for s in ('validation','test','shifted_test'):
        p=clf.predict_proba(X[idx[s]]); probs[s]=(y[idx[s]],p)
    records=[]
    for row in examples:
        p=clf.predict_proba(row.pop('feature').reshape(1,-1))[0]; row.update({'probabilities':p.tolist(),'predicted':int(p.argmax()),'accepted':bool(p.max()>=threshold)})
        records.append(row)
    summary['severity_recall']={}
    for s in ('test','shifted_test'):
        mask=idx[s]; yy,pr=probs[s]; sev=np.array([r['severity'] for r in meta])[mask]
        bins=[]
        for a,b in ((.2,.4),(.4,.6),(.6,.8),(.8,1.01)):
            keep=(sev>=a)&(sev<b)&(yy!=0)
            bins.append({'range':f'{a:.1f}–{min(b,1):.1f}','n':int(keep.sum()),'correct':float((pr.argmax(1)[keep]==yy[keep]).mean())})
        summary['severity_recall'][s]=bins
    (results/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (results/'examples.json').write_text(json.dumps(records,separators=(',',':')),encoding='utf-8')
    with (results/'split_manifest.csv').open('w',newline='',encoding='utf-8') as fh:
        writer=csv.DictWriter(fh,fieldnames=list(meta[0])); writer.writeheader(); writer.writerows(meta)
    with (results/'test_predictions.csv').open('w',newline='',encoding='utf-8') as fh:
        writer=csv.writer(fh); writer.writerow(['split','motor_id','actual','predicted','confidence','accepted']+[f'p_{i}' for i in range(len(CLASSES))])
        for s in ('test','shifted_test'):
            yy,p=probs[s]
            for r,a,b in zip([r for r in meta if r['split']==s],yy,p):
                writer.writerow([s,r['motor_id'],CLASSES[a],CLASSES[b.argmax()],b.max(),b.max()>=threshold,*b])
    joblib.dump({'model':clf,'feature_names':names,'classes':CLASSES,'threshold':threshold},results/'model.joblib',compress=3)
    make_report(ROOT,summary,records,probs)
    print(f'Complete: selected {winner}; {len(X):,} windows, {len(names)} features; results/metrics.json',flush=True)


if __name__=='__main__': main()

