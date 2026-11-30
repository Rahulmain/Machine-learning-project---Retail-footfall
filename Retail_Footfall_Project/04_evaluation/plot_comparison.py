from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

import sys
ROOT=Path(sys.argv[1])
D=pd.read_csv(ROOT/'comparison_data.csv')
labels=D['Model'].tolist()
y=np.arange(len(D))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
# Figure 1: forecasting accuracy and stability across partitions
fig,ax=plt.subplots(figsize=(9,5.0),layout='constrained')
for vals,offset,color,label in [(D['Validation MAE'],-.18,'#406884','Validation'),(D['Test MAE'],.18,'#9bbcc4','Test')]:
    b=ax.barh(y+offset,vals,height=.33,color=color,label=label)
    ax.bar_label(b,fmt='%.2f',padding=4,fontsize=9)
ax.set_yticks(y,labels); ax.invert_yaxis(); ax.set_xlim(0,132); ax.set_xlabel('Mean absolute error (customers per calendar day)'); ax.xaxis.grid(True,alpha=.18); ax.set_axisbelow(True); ax.legend(frameon=False,loc='lower right'); ax.set_title('Forecasting accuracy across validation and test periods',loc='left',pad=15)
fig.savefig(ROOT/'Comparison_Figure_1_Forecasting_MAE.png',dpi=300,bbox_inches='tight'); plt.close(fig)
# Figure 2: costs, ranked by validation loss
D=D.sort_values('Validation loss',kind='stable').reset_index(drop=True); y=np.arange(len(D)); labels=D['Model'].tolist()
fig,axs=plt.subplots(1,2,figsize=(12.5,5.2),sharey=True,layout='constrained')
for ax,period in zip(axs,['Validation','Test']):
    missing=D[f'{period} missing']*100; excess=D[f'{period} excess']*40; total=missing+excess
    ax.barh(y,missing,color='#ac624c',height=.62,label='Lost contribution profit'); ax.barh(y,excess,left=missing,color='#527b90',height=.62,label='Excess labor cost')
    for i,t in enumerate(total): ax.text(t+200,i,f'${t:,.0f}',va='center',fontsize=9,fontweight='bold' if i==0 else 'normal')
    ax.set_xlim(0,19000); ax.set_xticks([0,5000,10000,15000]); ax.xaxis.set_major_formatter(StrMethodFormatter('${x:,.0f}')); ax.set_xlabel('Assumed financial loss'); ax.xaxis.grid(True,alpha=.18); ax.set_axisbelow(True); ax.set_title(f'{period} ({197 if period=="Validation" else 196} operating days)',loc='left')
axs[0].set_yticks(y,labels); axs[0].invert_yaxis(); fig.suptitle('Staffing-related financial loss with a uniform +1 buffer',fontsize=15,fontweight='bold'); handles,leg=axs[0].get_legend_handles_labels(); fig.legend(handles,leg,loc='outside lower center',ncol=2,frameon=False); fig.savefig(ROOT/'Comparison_Figure_2_Financial_Loss.png',dpi=300,bbox_inches='tight'); plt.close(fig)
