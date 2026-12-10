"""Offline drift/performance monitor for a fresh transaction batch."""
import argparse,json
from pathlib import Path
import joblib,numpy as np,pandas as pd
from sklearn.metrics import precision_score,recall_score,f1_score
from src.common import FEATURES,ARTIFACTS,write_json

def psi(expected,observed):
    p=np.maximum(np.array(expected),1e-6);q=np.maximum(np.array(observed),1e-6)
    return float(np.sum((q-p)*np.log(q/p)))

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,default=ARTIFACTS/'monitoring.json')
    a=p.parse_args(); df=pd.read_csv(a.data)
    if len(df)==0 or not set(FEATURES).issubset(df): raise ValueError('Nonempty batch with required features expected')
    ref=json.loads((ARTIFACTS/'reference.json').read_text())
    drift={}
    for c in FEATURES:
        vals=df[c].dropna()
        bins=np.r_[-np.inf,ref[c]['cuts'],np.inf]
        counts=np.histogram(vals,bins=bins)[0]
        drift[c]=psi(ref[c]['proportions'],counts/counts.sum()) if counts.sum() else None
    alerts=[c for c,v in drift.items() if v is None or v>=.25]
    missing={c:float(df[c].isna().mean()) for c in FEATURES}
    missing_alerts=[c for c,v in missing.items() if v>.05]
    b=joblib.load(ARTIFACTS/'model.joblib')
    score=b['model'].predict_proba(b['preprocessor'].transform(df[FEATURES]))[:,1]
    pred=(score>=b['threshold']).astype(int)
    result={'rows':len(df),'model_version':b['version'],'psi':drift,'drift_alerts':alerts,
        'missing_fraction':missing,'missing_alerts':missing_alerts,'flagged_rate':float(pred.mean()),'labeled_metrics':None}
    perf_alert=False
    if 'Class' in df:
        labeled=df.Class.notna()
        y=df.loc[labeled,'Class']
        if not set(y.unique()).issubset({0,1}): raise ValueError('Class must be 0, 1 or null')
        if len(y):
            pr=pred[labeled.to_numpy()]
            result['labeled_metrics']={'labeled_rows':len(y),'fraud_labels':int(y.sum()),
               'precision':float(precision_score(y,pr,zero_division=0)),
               'recall':float(recall_score(y,pr,zero_division=0)),
               'f1':float(f1_score(y,pr,zero_division=0))}
            perf_alert=bool(y.sum()>=20 and (result['labeled_metrics']['recall']<.75 or result['labeled_metrics']['f1']<.70))
    result['performance_alert']=perf_alert
    result['retraining_recommended']=bool(alerts or missing_alerts or perf_alert)
    a.out.parent.mkdir(parents=True,exist_ok=True);write_json(a.out,result)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
