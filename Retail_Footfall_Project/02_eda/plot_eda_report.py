"""Generate numbered report figures from the original 600-day training CSV only.
Usage: python reproduce_figures.py --train /path/to/train_600.csv --out ./figures
Dependencies: pandas, numpy, matplotlib. No validation/test data or fitted models used.
"""
import argparse
from pathlib import Path
import calendar
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import StrMethodFormatter

p=argparse.ArgumentParser(); p.add_argument('--train',required=True,type=Path);p.add_argument('--out',type=Path,default=Path('figures'));args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(args.train,parse_dates=['Date']).sort_values('Date'); target='Customer number'
assert len(d)==600 and d.Date.min()==pd.Timestamp('2023-12-01') and d.Date.max()==pd.Timestamp('2025-07-22')
assert d.Date.is_unique and d[target].ge(0).all() and d.notna().all().all()
o=d[d[target]>0].copy();o['Weekend']=o.Date.dt.dayofweek>=5;o['Month']=o.Date.dt.month
assert len(o)==587
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':15,'axes.labelsize':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
colors=plt.rcParams['axes.prop_cycle'].by_key()['color']

def base(title,subtitle, ylabel, size=(8.6,4.8)):
    fig,ax=plt.subplots(figsize=size)
    fig.subplots_adjust(left=.13,right=.96,top=.79,bottom=.18)
    fig.text(.13,.94,title,fontsize=15,weight='bold',va='top')
    fig.text(.13,.86,subtitle,fontsize=10,va='top')
    ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    return fig,ax

def save(fig,name):
    fig.savefig(args.out/name,dpi=300,bbox_inches='tight',pad_inches=.18);plt.close(fig)

def bars(ax,labels,values,counts=None,dec=0,percentage=False):
    b=ax.bar(labels,values,width=.67); peak=max(values);ax.set_ylim(0,peak*1.23)
    for i,(r,v) in enumerate(zip(b,values)):
        label=f'{v:,.{dec}f}'+('%' if percentage else '')
        if counts is not None:label+=f'\n(n={counts[i]})'
        ax.text(r.get_x()+r.get_width()/2,v+peak*.025,label,ha='center',va='bottom',fontsize=10)
    return b

y=o[target]; q=y.quantile([.25,.5,.75]);
fig,ax=base('Distribution of daily customer footfall','Operating days only | n = 587','Number of operating days')
ax.hist(y,bins=np.arange(300,2101,100),edgecolor='white',linewidth=.8)
for (lab,val),sty,col in zip([('Q1',q.iloc[0]),('Median',q.iloc[1]),('Q3',q.iloc[2])],['--','-','--'],[colors[1],colors[2],colors[3]]):
    ax.axvline(val,ls=sty,c=col,lw=1.9,label=f'{lab} = {val:,.0f}')
ax.set_xlabel('Customers per operating day');ax.legend(frameon=False,loc='upper right');ax.set_xlim(300,2100);ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
save(fig,'Figure_01_Footfall_Distribution.png')

weather=['Sunny','Cloudy','Rain','Snow','Storm'];counts=d.Weather.value_counts().reindex(weather);w=o.groupby('Weather')[target].agg(['size','mean']).reindex(weather)
fig,ax=base('Distribution of weather conditions','All training dates, including closures | n = 600','Percentage of training days')
bars(ax,weather,(100*counts/len(d)).tolist(),counts.tolist(),2,True);ax.set_ylim(0,46)
save(fig,'Figure_02_Weather_Frequency.png')
fig,ax=base('Average customer footfall by weather','Operating days only | n = 587','Mean customers per operating day')
bars(ax,weather,w['mean'].tolist(),w['size'].tolist(),2);ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
save(fig,'Figure_03_Weather_and_Footfall.png')

eta=lambda col:sum(len(g)*(g[target].mean()-y.mean())**2 for _,g in o.groupby(col))/((y-y.mean())**2).sum()
cols=['Day of Week','Weekend','Month','Promotion']; labels=['Day of week','Weekend indicator','Month','Promotion'];vals=[eta(k) for k in cols]
fig,ax=base('Categorical associations with footfall','Operating days only | n = 587 | Unadjusted, one predictor at a time','',size=(8.6,4.5));fig.subplots_adjust(left=.24,right=.95,top=.79,bottom=.18)
ax.barh(labels,vals,height=.6);ax.invert_yaxis();ax.set_xlim(0,.56);ax.set_xlabel('Eta-squared (η²)');ax.grid(False);ax.grid(axis='x',alpha=.18)
for i,v in enumerate(vals):ax.text(v+.012,i,f'{v:.3f}',va='center')
save(fig,'Figure_04_Categorical_Association.png')

wd=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'];wkd=o.groupby('Day of Week')[target].agg(['size','mean']).reindex(wd);group=o.groupby('Weekend')[target].mean()
fig,ax=base('Customer footfall across the week','Operating days only | Weekday mean: 834.37; weekend mean: 1,207.92','Mean customers per operating day',size=(9.2,4.8))
b=bars(ax,['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],wkd['mean'].tolist(),dec=0)
for r in b[5:]:r.set_color(colors[1])
ax.hlines(group.loc[False],-.4,4.4,linestyles='dashed',colors=colors[0],linewidth=1.7);ax.hlines(group.loc[True],4.6,6.4,linestyles='dashed',colors=colors[1],linewidth=1.7);ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
save(fig,'Figure_05_Weekday_and_Weekend_Footfall.png')

promo=o.groupby('Promotion')[target].agg(['size','mean']).reindex([0,1]);fig,ax=base('Customer footfall by promotion status','Operating days only | Unadjusted difference: +236.17 customers','Mean customers per operating day',size=(7.3,4.6));bars(ax,['No promotion','Promotion active'],promo['mean'].tolist(),promo['size'].tolist(),2);ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
save(fig,'Figure_06_Promotion_and_Footfall.png')

z=(y-y.mean())/y.std(ddof=1);mad=(y-y.median()).abs().median();rz=.6745*(y-y.median())/mad;ext=o[(z.abs()>3)&(rz.abs()>3.5)];assert len(ext)==6 and ext.Weekend.all() and ext.Promotion.eq(1).all()
fig,ax=base('Extreme customer-demand observations','Six observations flagged by both Z-score and MAD; all are promotional weekends','Customers per operating day',size=(9.2,4.8));ax.scatter(o.Date,y,s=12,alpha=.36,label='Operating days',zorder=2);ax.scatter(ext.Date,ext[target],s=64,marker='D',edgecolor='white',linewidth=.7,color=colors[1],label='Six flagged observations',zorder=3);ax.set_ylim(250,2240);ax.legend(frameon=False,loc='upper left',ncol=2,fontsize=9);ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3));ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'));ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
save(fig,'Figure_07_Extreme_Demand_Observations.png')

mo=o.groupby('Month')[target].agg(['size','mean']).reindex(range(1,13));fig,ax=base('Monthly average customer footfall','Operating days grouped by calendar month | n = 587','Mean customers per operating day',size=(10.4,4.9));bars(ax,[calendar.month_abbr[i] for i in range(1,13)],mo['mean'].tolist(),dec=0);ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
save(fig,'Figure_08_Monthly_Footfall.png')
