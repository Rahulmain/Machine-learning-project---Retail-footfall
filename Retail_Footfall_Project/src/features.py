"""Original deterministic calendar features and candidate specifications. No target history."""
from datetime import date,timedelta
import numpy as np
import pandas as pd
TARGET='Customer number'

def easter_sunday(y:int)->date:
    a=y%19; b,c=divmod(y,100); d,e=divmod(b,4); f=(b+8)//25;g=(b-f+1)//3
    h=(19*a+b-d-g+15)%30; i,k=divmod(c,4);l=(32+2*e+2*i-h-k)%7;m=(a+11*h+22*l)//451
    month,day=divmod(h+l-7*m+114,31)
    return date(y,month,day+1)


def nth_weekday(y:int,m:int,w:int,n:int)->date:
    d=date(y,m,1)
    return d+timedelta(days=(w-d.weekday())%7+7*(n-1))


def retail_calendar(y:int):
    easter=easter_sunday(y)
    v=date(y,5,24)
    while v.weekday()!=0:v-=timedelta(days=1)
    return {
        date(y,1,1):'New Years Day',nth_weekday(y,2,0,3):'Family Day',
        easter-timedelta(days=2):'Good Friday', easter:'Easter Sunday',
        v:'Victoria Day',date(y,7,1):'Canada Day',
        nth_weekday(y,9,0,1):'Labour Day',nth_weekday(y,10,0,2):'Thanksgiving',
        date(y,12,25):'Christmas Day',date(y,12,26):'Boxing Day',
    }

CLOSED_HOLIDAYS={'New Years Day','Good Friday','Easter Sunday','Victoria Day','Canada Day','Labour Day','Christmas Day'}


def make_features(frame:pd.DataFrame):
    df=frame.copy()
    df['Date']=pd.to_datetime(df['Date'])
    df=df.sort_values('Date').reset_index(drop=True)
    assert not df['Date'].duplicated().any()
    assert (df['Date'].diff().dropna()==pd.Timedelta(days=1)).all()
    assert (df.Date.dt.day_name()==df['Day of Week']).all()
    df['day']=df.Date.dt.day
    df['month']=df.Date.dt.month
    df['year']=df.Date.dt.year
    df['month_category']=df.Date.dt.month.astype(str)
    # Absolute, deterministic origin shared across train/validation/test.
    df['time_years']=(df.Date-pd.Timestamp('2023-12-01')).dt.days/365.25
    day_of_year=df.Date.dt.dayofyear
    for k in (1,2):
        df[f'annual_sin_{k}']=np.sin(2*np.pi*k*day_of_year/365.25)
        df[f'annual_cos_{k}']=np.cos(2*np.pi*k*day_of_year/365.25)
    df['is_weekend']=(df.Date.dt.weekday>=5).astype(int)
    df['is_payday_window']=df.Date.dt.day.isin([1,2,15,16]).astype(int)
    df['weekend_x_promotion']=df.is_weekend*df.Promotion
    df['holiday_x_promotion']=df.holiday_flag*df.Promotion
    df['month_x_promotion']=df.month*df.Promotion
    df['back_to_school']=(((df.Date.dt.month==8)&(df.Date.dt.day>=18))|
                          ((df.Date.dt.month==9)&(df.Date.dt.day<=5))).astype(int)
    df['preholiday_shopping']=(((df.Date.dt.month==11)&(df.Date.dt.day>=18))|
                              ((df.Date.dt.month==12)&(df.Date.dt.day<=24))).astype(int)
    labels={d:name for y in set(df.Date.dt.year) for d,name in retail_calendar(int(y)).items()}
    df['holiday_name']=df.Date.dt.date.map(labels).fillna('')
    df['_closed']=df['holiday_name'].isin(CLOSED_HOLIDAYS)
    df['is_boxing_day']=(df.holiday_name=='Boxing Day').astype(int)
    df['is_family_day']=(df.holiday_name=='Family Day').astype(int)
    df['is_thanksgiving']=(df.holiday_name=='Thanksgiving').astype(int)
    black_fridays={nth_weekday(y,11,3,4)+timedelta(days=1) for y in set(df.Date.dt.year)}
    df['is_black_friday']=df.Date.dt.date.isin(black_fridays).astype(int)
    if TARGET in df:
        assert ((df[TARGET]==0)==df['_closed']).all(), 'closure calendar inconsistent with training labels'
    return df

SPEC={
    'baseline_7': {
        'categorical':['Day of Week','Weather'],
        'numeric':['day','month','year','holiday_flag','Promotion']},
    'cyclic_annual': {
        'categorical':['Day of Week','Weather'],
        'numeric':['time_years','annual_sin_1','annual_cos_1','holiday_flag','Promotion','is_payday_window']},
    'cyclic_plus_interactions': {
        'categorical':['Day of Week','Weather'],
        'numeric':['time_years','annual_sin_1','annual_cos_1','annual_sin_2','annual_cos_2',
                   'holiday_flag','Promotion','is_payday_window','weekend_x_promotion','holiday_x_promotion']},
    'month_dummies_plus_interactions': {
        'categorical':['Day of Week','Weather','month_category'],
        'numeric':['time_years','holiday_flag','Promotion','is_payday_window',
                   'weekend_x_promotion','holiday_x_promotion']},
    'original_selected_interactions': {
        'categorical':['Day of Week','Weather'],
        'numeric':['day','month','year','holiday_flag','Promotion',
                   'weekend_x_promotion','holiday_x_promotion','month_x_promotion']},
    'retail_event_calendar': {
        'categorical':['Day of Week','Weather','month_category'],
        'numeric':['time_years','holiday_flag','Promotion','is_payday_window','weekend_x_promotion',
                   'holiday_x_promotion','back_to_school','preholiday_shopping',
                   'is_boxing_day','is_family_day','is_thanksgiving','is_black_friday']},
}


