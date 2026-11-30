"""Generate 1000-day reproducible SYNTHETIC southern Ontario retail footfall.
Retains the six-column architecture of the original 500-day dataset.
All customer demand, weather, events and campaigns are simulated; this is not real data.

Output includes a complete archived master and split files. Only train/validation files
may be used for model selection; test targets are held in LOCKED_labels_200.csv.
"""
from __future__ import annotations
import csv, json, math
from calendar import monthrange
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent / "regenerated"
ROOT.mkdir(exist_ok=True)
SEED=20261123
START=date(2023,12,1)
N=1000
END=START+timedelta(days=N-1)
COLUMNS=['Date','Day of Week','Weather','holiday_flag','Promotion','Customer number']
WEATHER=['Sunny','Cloudy','Rain','Snow','Storm']
WEATHER_WEIGHTS={
1:[.24,.32,.12,.27,.05],2:[.25,.33,.12,.25,.05],3:[.26,.35,.24,.12,.03],
4:[.34,.36,.26,.02,.02],5:[.37,.32,.28,0,.03],6:[.40,.31,.26,0,.03],
7:[.43,.31,.23,0,.03],8:[.44,.29,.24,0,.03],9:[.40,.33,.25,0,.02],
10:[.31,.34,.32,.01,.02],11:[.26,.36,.27,.08,.03],12:[.23,.31,.18,.23,.05]}
WEATHER_EFFECT={'Sunny':1.045,'Cloudy':1.,'Rain':.91,'Snow':.82,'Storm':.68}
WEEKDAY_EFFECT=[.84,.87,.91,.99,1.15,1.45,1.28]
MONTH_EFFECT={1:.84,2:.86,3:.91,4:.97,5:1.01,6:1.05,7:1.07,8:1.10,9:1.00,10:1.03,11:1.08,12:1.17}
CLOSED_HOLIDAYS={"New Years Day","Good Friday","Easter Sunday","Victoria Day","Canada Day","Labour Day","Christmas Day"}

def easter_sunday(y):
 a=y%19; b,c=divmod(y,100); d,e=divmod(b,4);f=(b+8)//25;g=(b-f+1)//3
 h=(19*a+b-d-g+15)%30; i,k=divmod(c,4);l=(32+2*e+2*i-h-k)%7;m=(a+11*h+22*l)//451
 month,day=divmod(h+l-7*m+114,31)
 return date(y,month,day+1)
def nth_weekday(y,m,w,n):
 d=date(y,m,1);return d+timedelta(days=(w-d.weekday())%7+7*(n-1))
def holidays(y):
 e=easter_sunday(y); v=date(y,5,24)
 while v.weekday()!=0:v-=timedelta(days=1)
 return {date(y,1,1):'New Years Day',nth_weekday(y,2,0,3):'Family Day',
 e-timedelta(days=2):'Good Friday',e:'Easter Sunday',v:'Victoria Day',
 date(y,7,1):'Canada Day',nth_weekday(y,9,0,1):'Labour Day',
 nth_weekday(y,10,0,2):'Thanksgiving',date(y,12,25):'Christmas Day',
 date(y,12,26):'Boxing Day'}
def write_csv(name,rows,columns):
 with (ROOT/name).open('w',newline='',encoding='utf-8') as f:
  out=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');out.writeheader();out.writerows(rows)
def build():
 rng=np.random.default_rng(SEED)
 dates=[START+timedelta(days=i) for i in range(N)]
 names={d:name for year in range(2023,2027) for d,name in holidays(year).items()}
 # This particular shop follows the earlier policy of voluntarily closing on
 # Victoria Day in 2026, irrespective of any changes to mandatory closures.
 closed={d for d,name in names.items() if name in CLOSED_HOLIDAYS}
 campaigns=set()
 for year in range(2023,2027):
  for month in range(1,13):
   last=monthrange(year,month)[1]
   for lo,hi in [(5,12),(20,min(27,last))]:
    first=int(rng.integers(lo,hi+1));days=int(rng.integers(2,6))
    campaigns.update(date(year,month,day) for day in range(first,min(last+1,first+days)))
   if rng.random()<.35:campaigns.add(date(year,month,int(rng.integers(1,last+1))))
  campaigns.update(date(year,8,23)+timedelta(days=i) for i in range(10))
  black_friday=nth_weekday(year,11,3,4)+timedelta(days=1)
  campaigns.update(black_friday+timedelta(days=i) for i in range(-4,4))
  campaigns.update(date(year,12,26)+timedelta(days=i) for i in range(6))
  campaigns.update(date(year,12,18)+timedelta(days=i) for i in range(6))
 campaigns.difference_update(closed)
 weather=[];prev=None
 for d in dates:
  prob=np.asarray(WEATHER_WEIGHTS[d.month],dtype=float);prob=prob/prob.sum()
  if prev is not None and prob[WEATHER.index(prev)]>0 and rng.random()<.27: w=prev
  else:w=str(rng.choice(WEATHER,p=prob))
  weather.append(w);prev=w
 black_fridays={nth_weekday(y,11,3,4)+timedelta(days=1) for y in range(2023,2027)}
 traffic_state=0.;rows=[]
 for i,(d,w) in enumerate(zip(dates,weather)):
  holiday=names.get(d,'');promo=int(d in campaigns);is_closed=d in closed
  traffic_state=.55*traffic_state+float(rng.normal(0,.050))
  if is_closed: count=0
  else:
   trend=1+.045*i/(N-1)
   factor=WEEKDAY_EFFECT[d.weekday()]*MONTH_EFFECT[d.month]*WEATHER_EFFECT[w]*trend
   if promo:factor*=1.17+.06*int(d.weekday()>=5)+float(rng.uniform(-.045,.065))
   if (d.month==8 and d.day>=18) or (d.month==9 and d.day<=5):factor*=1.11
   if (d.month==11 and d.day>=18) or (d.month==12 and d.day<=24):factor*=1.13
   if d in black_fridays:factor*=1.35
   if holiday=='Boxing Day':factor*=1.48
   elif holiday=='Thanksgiving':factor*=.90
   elif holiday=='Family Day':factor*=1.13
   if d.day in (1,2,15,16):factor*=1.055
   surprise=rng.random()
   if surprise<.018:factor*=float(rng.uniform(.70,.86))
   elif surprise>.982:factor*=float(rng.uniform(1.12,1.28))
   mean=max(1.,820.*factor*math.exp(traffic_state))
   k=240.;count=max(1,int(rng.negative_binomial(k,k/(k+mean))))
  rows.append(dict(zip(COLUMNS,[d.isoformat(),d.strftime('%A'),w,int(bool(holiday)),promo,count])))
 return rows,names,closed

def main():
 rows,names,closed=build()
 assert len(rows)==N and len({r['Date'] for r in rows})==N
 assert list(rows[0])==COLUMNS
 assert all(date.fromisoformat(r['Date'])==START+timedelta(days=i) for i,r in enumerate(rows))
 assert all(date.fromisoformat(r['Date']).strftime('%A')==r['Day of Week'] for r in rows)
 assert all(r['Weather'] in WEATHER for r in rows)
 assert all(r['holiday_flag']==int(date.fromisoformat(r['Date']) in names) for r in rows)
 assert all(r['Promotion'] in (0,1) and r['holiday_flag'] in (0,1) for r in rows)
 assert all(isinstance(r['Customer number'],int) and r['Customer number']>=0 for r in rows)
 assert all((r['Customer number']==0)==(date.fromisoformat(r['Date']) in closed) for r in rows)
 assert all(r['Promotion']==0 for r in rows if r['Customer number']==0)
 assert all(not(r['Weather']=='Snow' and date.fromisoformat(r['Date']).month in (6,7,8,9)) for r in rows)
 assert rows[599]['Date']=='2025-07-22' and rows[600]['Date']=='2025-07-23'
 assert rows[799]['Date']=='2026-02-07' and rows[800]['Date']=='2026-02-08'
 assert rows[999]['Date']=='2026-08-26'
 train,validation,test=rows[:600],rows[600:800],rows[800:]
 write_csv('retail_footfall_1000_days_FULL_ARCHIVE.csv',rows,COLUMNS)
 write_csv('train_600.csv',train,COLUMNS)
 write_csv('validation_200.csv',validation,COLUMNS)
 write_csv('test_200_FEATURES_ONLY.csv',test,COLUMNS[:-1])
 # Intentionally not loaded by model selection or forecast script; do not inspect until final scoring.
 write_csv('LOCKED_test_200_labels_DO_NOT_OPEN.csv',test,['Date','Customer number'])
 metadata={
  'scenario':'single mid-sized general merchandise store, southern Ontario; deliberately synthetic',
  'dataset_rows':N,'date_range':[START.isoformat(),END.isoformat()],
  'schema':COLUMNS,'seed':SEED,
  'splits':{label:{'rows':len(part),'start':part[0]['Date'],'end':part[-1]['Date'],
  'closure_days':sum(r['Customer number']==0 for r in part)} for label,part in [('train',train),('validation',validation),('test',test)]},
  'overall':{'mean_customers_including_closures':round(float(np.mean([r['Customer number'] for r in rows])),2),
    'weekend_open_mean':round(float(np.mean([r['Customer number'] for r in rows if r['Customer number'] and date.fromisoformat(r['Date']).weekday()>=5])),2),
    'weekday_open_mean':round(float(np.mean([r['Customer number'] for r in rows if r['Customer number'] and date.fromisoformat(r['Date']).weekday()<5])),2),
    'promotion_days':sum(r['Promotion'] for r in rows),
    'holiday_days':sum(r['holiday_flag'] for r in rows),
    'closure_days':sum(r['Customer number']==0 for r in rows),
    'weather_counts':dict(Counter(r['Weather'] for r in rows))},
  'sealing':'The full archive and locked-label CSV contain test labels. Model script must not open them. Test feature file excludes Customer number.',
  'important':'Data are synthetic. Assumes observed future weather and known planned promotions. The 2026 Victoria Day closure is a voluntary store-specific assumption, not a claim of a legal mandate.',
  'source_references':['https://www.ontario.ca/page/retail-business-holidays','https://www.ontario.ca/document/your-guide-employment-standards-act-0/public-holidays']
 }
 (ROOT/'dataset_audit.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
 print(json.dumps(metadata,indent=2))
if __name__=='__main__':main()
