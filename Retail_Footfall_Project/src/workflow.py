"""Common evaluation and freeze helpers for all retained models."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error,mean_squared_error
from sklearn.model_selection import PredefinedSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from .features import make_features,SPEC,TARGET
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'01_data'
OUT=ROOT/'05_report_outputs'/'reproduced'
OUT.mkdir(parents=True,exist_ok=True)
SEED=101
FEATURE_SETS=['baseline_7','month_dummies_plus_interactions','retail_event_calendar']
MODELS={'linear':'Linear Regression','ridge':'Ridge','elastic_net':'Elastic Net','random_forest':'Random Forest','gradient_boosting':'Gradient Boosting','svr':'SVR (linear kernel)'}

def load_development():
    tr,va,te=[make_features(pd.read_csv(DATA/f)) for f in ['train_600.csv','validation_200.csv','test_200_FEATURES_ONLY.csv']]
    assert [len(d) for d in (tr,va,te)]==[600,200,200]
    assert [int((~d._closed).sum()) for d in (tr,va,te)]==[587,197,196]
    assert tr.Date.max()+pd.Timedelta(days=1)==va.Date.min()
    assert va.Date.max()+pd.Timedelta(days=1)==te.Date.min()
    assert TARGET not in te
    return tr,va,te

def cols(spec): return SPEC[spec]['categorical']+SPEC[spec]['numeric']

def preprocessing(spec,mode):
    cat=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
    if mode=='all': cat=Pipeline([('encode',cat),('scale',StandardScaler())])
    num='passthrough' if mode=='none' else StandardScaler()
    return ColumnTransformer([('categorical',cat,SPEC[spec]['categorical']),('numeric',num,SPEC[spec]['numeric'])],remainder='drop',sparse_threshold=0)

def fit_open(model, frame, spec):
    # Remove closed days
    op = frame.loc[frame["_closed"] == False]
    feature_columns = cols(spec)
    X_train = op[feature_columns]
    y_train = op[TARGET]
    model.fit(X_train, y_train)
    return model

def forecast(model,frame,spec):
    p=np.maximum(0.,np.asarray(model.predict(frame[cols(spec)]),float))
    p[frame._closed.to_numpy()]=0.
    return p

def accuracy(frame,p):
    return {'MAE':mean_absolute_error(frame[TARGET],p),'RMSE':np.sqrt(mean_squared_error(frame[TARGET],p))}

def staff_daily(frame,p,buffer=1):
    op=~frame._closed.to_numpy(); p=np.asarray(p,float)
    needed=np.ceil(frame[TARGET].to_numpy()/90).astype(int)
    scheduled=np.maximum(0,np.ceil(np.maximum(0,p)/90).astype(int)+np.asarray(buffer,dtype=int))
    scheduled[~op]=0; needed[~op]=0
    gap=scheduled-needed
    return pd.DataFrame({'Date':frame.Date.to_numpy(),'Open':op,'Actual':frame[TARGET].to_numpy(),'Predicted':p,'Required staff':needed,'Scheduled staff':scheduled,'Missing':np.maximum(0,-gap),'Excess':np.maximum(0,gap),'Financial loss':100*np.maximum(0,-gap)+40*np.maximum(0,gap)})

def staffing(frame,p,buffer=1):
    d=staff_daily(frame,p,buffer); d=d[d.Open]; n=len(d); m=d.Missing; e=d.Excess
    return {'Operating days':n,'Understaffed days':int((m>0).sum()),'Overstaffed days':int((e>0).sum()),'Exactly staffed days':int(((m==0)&(e==0)).sum()),'Understaffing rate (%)':100*(m>0).mean(),'Overstaffing rate (%)':100*(e>0).mean(),'Exactly staffed rate (%)':100*((m==0)&(e==0)).mean(),'Total Missing Staff':int(m.sum()),'Total Excess Staff':int(e.sum()),'Lost contribution profit':int(100*m.sum()),'Excess labor cost':int(40*e.sum()),'Total financial loss':int(d['Financial loss'].sum()),**{f'Short by {k}':int((m==k).sum()) for k in (1,2,3)},'Short by 4+':int((m>=4).sum()),**{f'Over by {k}':int((e==k).sum()) for k in (1,2,3)},'Over by 4+':int((e>=4).sum())}

def chronological_cv(tr,va):
    a=tr.loc[~tr._closed]; b=va.loc[~va._closed]
    return pd.concat([a,b],ignore_index=True),PredefinedSplit(np.r_[np.full(len(a),-1),np.zeros(len(b),dtype=int)])

def freeze(slug, variants,tr,va,te):
    """Each variant: (label, estimator, feature specification, validation predictions, params)."""
    from joblib import dump
    folder=OUT/slug; folder.mkdir(exist_ok=True)
    validation=[]; future=[]; audit={}
    for label,est,spec,pv,params in variants:
        final=fit_open(est,pd.concat([tr,va],ignore_index=True),spec)
        p=forecast(final,te,spec)
        v=va[['Date','Day of Week','Weather','holiday_flag','Promotion',TARGET]].copy();v['Variant']=label;v['Predicted customers']=np.round(pv,6);validation.append(v)
        f=te[['Date','Day of Week','Weather','holiday_flag','Promotion']].copy();f['Variant']=label;f['Predicted customers']=np.round(p,6);future.append(f)
        audit[label]={'feature_spec':spec,'columns':cols(spec),'parameters':params,'transformed_features':int(final.named_steps['pre'].transform(te[cols(spec)].iloc[:1]).shape[1]),'validation_metrics':accuracy(va,pv),'refitted_open_days':784}
        dump(final,folder/(label+'.joblib'))
    pd.concat(validation).to_csv(folder/'validation_predictions.csv',index=False)
    frozen=folder/'frozen_test_predictions.csv';pd.concat(future).to_csv(frozen,index=False)
    audit['sha256']=hashlib.sha256(frozen.read_bytes()).hexdigest();audit['test_labels_loaded']=False
    (folder/'selection.json').write_text(json.dumps(audit,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)))
    return audit
