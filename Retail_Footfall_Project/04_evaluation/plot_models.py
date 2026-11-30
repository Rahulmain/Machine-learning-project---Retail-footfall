"""Regenerate report-equivalent model figures from the saved search and prediction records."""
from pathlib import Path
import ast,sys
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.workflow import *

def draw(source='archived'):
    records=ROOT/'05_report_outputs'/source;out=OUT/'model_figures';out.mkdir(exist_ok=True)
    labels=pd.read_csv(DATA/'LOCKED_test_200_labels_DO_NOT_OPEN.csv')
    prefixes={'linear':'LR','ridge':'Ridge','elastic_net':'EN','random_forest':'RF','gradient_boosting':'GB','svr':'SVR'}
    names={'baseline_7':'Original 7','original_selected_interactions':'Original + interactions','cyclic_annual':'Cyclical','cyclic_plus_interactions':'Cyclical + interactions','month_dummies_plus_interactions':'Month + interactions','retail_event_calendar':'Retail-event calendar'}
    def save(fig,prefix,n,desc):
        fig.savefig(out/f'{prefix}_Figure_{n}_{desc}.png',dpi=300,bbox_inches='tight');plt.close(fig)
    def bar(ax,labels,values,title,ylabel):
        bars=ax.barh(labels,values);ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=8);ax.invert_yaxis();ax.set(xlabel=ylabel,title=title,xlim=(0,max(values)*1.21));ax.grid(axis='x',alpha=.18)
    for slug,title in MODELS.items():
        prefix=prefixes[slug];f=records/slug
        t=pd.read_csv(f/'search_trials.csv');screen=f/'feature_screen.csv';fc=pd.read_csv(screen) if screen.exists() else t
        feat_col=next(c for c in ['Specification','Feature set','Features'] if c in fc);mae_col=next(c for c in ['Validation MAE','MAE'] if c in fc);rmse_col=next(c for c in ['Validation RMSE','RMSE'] if c in fc)
        best=fc.sort_values([mae_col,rmse_col]).groupby(feat_col).head(1)
        if slug in ['linear','ridge','elastic_net','random_forest']:
            fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained');bar(ax,[names.get(x,x) for x in best[feat_col]],best[mae_col],title+' — feature selection','Validation MAE (customers)');save(fig,prefix,1,'Feature_Comparison')
        if slug in ['ridge','elastic_net']:
            sel=t[t.Specification.eq('month_dummies_plus_interactions')];fig,ax=plt.subplots(figsize=(7,4),layout='constrained');
            if slug=='ridge':
                sel=sel.sort_values('alpha');ax.semilogx(sel.alpha,sel[mae_col],marker='o');ax.set(xlabel='Alpha',ylabel='Validation MAE',title='Ridge regularization')
            else:
                z=sel.pivot(index='l1_ratio',columns='alpha',values=mae_col);im=ax.imshow(z,aspect='auto');ax.set(xticks=range(len(z.columns)),xticklabels=z.columns,yticks=range(len(z.index)),yticklabels=z.index,xlabel='Alpha',ylabel='L1 ratio',title='Elastic Net validation MAE');fig.colorbar(im,ax=ax)
            save(fig,prefix,'1b','Regularization')
        if slug in ['random_forest','gradient_boosting']:
            p=pd.DataFrame([ast.literal_eval(s) for s in t.params]);p['MAE']=-t.mean_test_score
            keys=['bootstrap','max_samples','n_estimators','max_features'] if slug=='random_forest' else ['max_depth','min_samples_leaf','min_samples_split','subsample','max_features','loss'];fig,axes=plt.subplots(2,3 if len(keys)==6 else 2,figsize=(12,7),layout='constrained')
            for ax,key in zip(axes.flat,keys):
                c=next(i for i in p if i.endswith('__'+key));sub=p
                if key=='max_samples':sub=p[p.rf__bootstrap];s=sub[c].map(lambda x:'100%' if pd.isna(x) else str(x))
                else:s=sub[c].map(lambda x:'All/None' if pd.isna(x) else str(x))
                mins=sub.groupby(s).MAE.min();bar(ax,mins.index,mins.values,key,'Best open-day MAE')
            fig.suptitle(title+' — validation grid minima');save(fig,prefix,2 if slug=='random_forest' else 1,'Hyperparameter_Selection')
        if slug=='svr':
            k=pd.read_csv(f/'kernel_comparison.csv');c=next(c for c in ['Validation MAE','MAE'] if c in k);b=k.groupby('Kernel')[c].min();fig,ax=plt.subplots(figsize=(7,4),layout='constrained');bar(ax,b.index,b.values,'SVR kernel comparison','Validation MAE');save(fig,prefix,1,'Kernel_Comparison')
        g=pd.read_csv(f/'frozen_test_predictions.csv');g=make_features(g[g.Variant=='selected'].merge(labels,on='Date',validate='one_to_one'));p=g['Predicted customers']
        fig,ax=plt.subplots(figsize=(12,4),layout='constrained');ax.plot(g.Date,g[TARGET],label='Actual');ax.plot(g.Date,p,label='Predicted');ax.legend();ax.set(title=title+' — test predictions',ylabel='Customers',xlabel='Date');save(fig,prefix,3 if slug=='random_forest' else 2,'Actual_vs_Predicted')
        m=[staffing(g,p,b) for b in [0,1]];fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained');a=axes[0];bottom=np.zeros(2)
        for c,label in [('Understaffed days','Understaffed'),('Exactly staffed days','Exactly staffed'),('Overstaffed days','Overstaffed')]:
            val=np.array([x[c] for x in m]);a.bar(['0','+1'],val,bottom=bottom,label=label);bottom+=val
        a.set(title='Staffing outcomes',xlabel='Buffer',ylabel='Operating days');a.legend(fontsize=8)
        a=axes[1];missing=[x['Lost contribution profit'] for x in m];excess=[x['Excess labor cost'] for x in m];a.bar(['0','+1'],missing,label='Lost contribution profit');a.bar(['0','+1'],excess,bottom=missing,label='Excess labor cost');a.set(title='Financial loss',xlabel='Buffer',ylabel='Dollars');a.legend(fontsize=8);fig.suptitle(title);save(fig,prefix,4 if slug=='random_forest' else 3,'Staffing_and_Financial_Loss')
        if slug=='random_forest':
            fig,ax=plt.subplots(figsize=(6,4),layout='constrained');ax.bar(['0','+1'],missing,label='Lost contribution profit');ax.bar(['0','+1'],excess,bottom=missing,label='Excess labor cost');ax.legend();ax.set(xlabel='Buffer',ylabel='Dollars',title='Random Forest financial impact');save(fig,prefix,5,'Financial_Loss')
if __name__=='__main__':draw(sys.argv[1] if len(sys.argv)>1 else 'archived')
