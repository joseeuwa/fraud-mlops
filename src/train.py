"""Train, validate and evaluate an XGBoost fraud model; no test-set tuning."""
import argparse, hashlib, time, platform
from datetime import datetime, timezone
from pathlib import Path
import joblib, numpy as np, pandas as pd, sklearn, xgboost
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, ParameterSampler
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, RocCurveDisplay, PrecisionRecallDisplay,
    ConfusionMatrixDisplay, precision_recall_curve)
from xgboost import XGBClassifier
from src.common import FEATURES, ARTIFACTS, write_json
SEED=42

def metrics(y,p,t):
    pred=(p>=t).astype(int)
    return dict(precision=float(precision_score(y,pred,zero_division=0)),
        recall=float(recall_score(y,pred,zero_division=0)),
        f1=float(f1_score(y,pred,zero_division=0)),roc_auc=float(roc_auc_score(y,p)),
        average_precision=float(average_precision_score(y,p)),
        confusion_matrix=confusion_matrix(y,pred,labels=[0,1]).tolist())

def distribution_reference(X):
    ref={}
    for c in FEATURES:
        vals=X[c].dropna().to_numpy()
        edges=np.unique(np.quantile(vals,np.linspace(.1,.9,9)))
        bins=np.r_[-np.inf,edges,np.inf]
        counts=np.histogram(vals,bins=bins)[0]
        ref[c]={'cuts':edges.tolist(),'proportions':(counts/counts.sum()).tolist()}
    return ref

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('data/creditcard.csv'))
    parser.add_argument('--out',type=Path,default=ARTIFACTS)
    parser.add_argument('--trials',type=int,default=6)
    parser.add_argument('--jobs',type=int,default=4)
    a=parser.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    started=time.time()
    raw=pd.read_csv(a.data)
    required=FEATURES+['Class']
    if set(raw.columns)!=set(required): raise ValueError('Expected exactly the Kaggle creditcard.csv schema')
    if not all(pd.api.types.is_numeric_dtype(raw[c]) for c in required): raise ValueError('All columns must be numeric')
    if raw.Class.isna().any() or set(raw.Class.unique())!={0,1}: raise ValueError('Class must contain 0 and 1 with no missing labels')
    if np.isinf(raw[FEATURES].to_numpy()).any(): raise ValueError('Infinite values not supported')
    raw_counts=raw.Class.value_counts().sort_index()
    missing={c:int(raw[c].isna().sum()) for c in required}
    df=raw.drop_duplicates().copy()
    if df[FEATURES].isna().all().any(): raise ValueError('Entire feature missing')
    X=df[FEATURES]; y=df.Class.astype(int)
    Xtr,Xtemp,ytr,ytemp=train_test_split(X,y,test_size=.30,stratify=y,random_state=SEED)
    Xva,Xte,yva,yte=train_test_split(Xtemp,ytemp,test_size=.50,stratify=ytemp,random_state=SEED)
    preprocess=ColumnTransformer([
        ('scaled',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),['Time','Amount']),
        ('pca',SimpleImputer(strategy='median'),[f'V{i}' for i in range(1,29)])
    ])
    Xt=preprocess.fit_transform(Xtr); Xv=preprocess.transform(Xva); Xe=preprocess.transform(Xte)
    weight=float((ytr==0).sum()/(ytr==1).sum())
    search={'n_estimators':[100,180,250],'max_depth':[3,5,7],'learning_rate':[.05,.1,.2],
        'subsample':[.8,1.0],'colsample_bytree':[.8,1.0]}
    best=None; history=[]
    for i,params in enumerate(ParameterSampler(search,n_iter=a.trials,random_state=SEED)):
        model=XGBClassifier(**params,scale_pos_weight=weight,eval_metric='aucpr',
            tree_method='hist',random_state=SEED,n_jobs=a.jobs)
        model.fit(Xt,ytr)
        pv=model.predict_proba(Xv)[:,1]
        ap=float(average_precision_score(yva,pv))
        history.append({'trial':i+1,**params,'validation_ap':ap})
        print(f'Trial {i+1}: AP={ap:.5f}',flush=True)
        if best is None or ap>best[0]: best=(ap,model,pv,params)
    _,model,pv,params=best
    pr,rc,thresholds=precision_recall_curve(yva,pv)
    f=2*pr[:-1]*rc[:-1]/np.maximum(pr[:-1]+rc[:-1],1e-15)
    t=float(thresholds[int(np.argmax(f))])
    pt=model.predict_proba(Xe)[:,1]
    vm=metrics(yva,pv,t); tm=metrics(yte,pt,t)
    version=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    datahash=hashlib.file_digest(a.data.open('rb'),'sha256').hexdigest()
    record={'model_version':version,'dataset_sha256':datahash,'raw_rows':len(raw),
        'raw_class_counts':{str(k):int(v) for k,v in raw_counts.items()},
        'duplicate_rows_removed':len(raw)-len(df),'missing_values':missing,'clean_rows':len(df),
        'split':{n:{'rows':len(ys),'fraud':int(ys.sum())} for n,ys in [('train',ytr),('validation',yva),('test',yte)]},
        'seed':SEED,'scale_pos_weight':weight,'best_params':params,'threshold':t,
        'validation':vm,'test':tm,'trials':history,
        'versions':{'python':platform.python_version(),'xgboost':xgboost.__version__,'sklearn':sklearn.__version__,'numpy':np.__version__},
        'elapsed_seconds':round(time.time()-started,2)}
    bundle={'preprocessor':preprocess,'model':model,'threshold':t,'features':FEATURES,'version':version}
    joblib.dump(bundle,a.out/'model.joblib',compress=3)
    write_json(a.out/'metrics.json',record)
    write_json(a.out/'reference.json',distribution_reference(Xtr))
    pd.DataFrame(history).to_csv(a.out/'experiments.csv',index=False)
    pd.DataFrame({'actual':yte.to_numpy(),'score':pt,'prediction':(pt>=t).astype(int)}).to_csv(a.out/'test_predictions.csv',index=False)
    # Known example payloads from holdout; values are anonymized PCA features.
    for label,prediction,name in [(0,0,'example_legitimate.json'),(1,1,'example_fraud.json'),(1,0,'example_missed_fraud.json')]:
        matching=np.flatnonzero((yte.to_numpy()==label)&((pt>=t)==prediction))
        if not len(matching): continue
        row=Xte.iloc[matching[0]]
        write_json(a.out/name,{'features':{k:float(row[k]) if pd.notna(row[k]) else None for k in FEATURES}})
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    ax[0].bar(['Legitimate','Fraud'],raw_counts.values,color=['#285b82','#d97739']); ax[0].set_yscale('log');ax[0].set_title('Class counts (log scale)')
    for i,v in enumerate(raw_counts.values): ax[0].text(i,v*1.12,f'{v:,}',ha='center')
    ax[0].set_ylim(1,1e6)
    for label,color in [(0,'#285b82'),(1,'#d97739')]:
        vals=df.loc[df.Class==label,'Amount'].dropna()
        ax[1].hist(np.log1p(vals.clip(lower=0)),bins=35,density=True,alpha=.55,label=str(label),color=color)
    ax[1].set_title('Transaction amount by class');ax[1].set_xlabel('log(1 + Amount)');ax[1].legend(title='Class')
    fig.tight_layout();fig.savefig(a.out/'eda.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(13,4))
    ConfusionMatrixDisplay(np.array(tm['confusion_matrix']),display_labels=['Legitimate','Fraud']).plot(ax=ax[0],colorbar=False,cmap='Blues')
    RocCurveDisplay.from_predictions(yte,pt,ax=ax[1]);PrecisionRecallDisplay.from_predictions(yte,pt,ax=ax[2])
    fig.tight_layout();fig.savefig(a.out/'evaluation.png',dpi=150);plt.close(fig)
    print('Test:',tm,flush=True)
if __name__=='__main__': main()
