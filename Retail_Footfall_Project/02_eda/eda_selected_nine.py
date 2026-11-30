#!/usr/bin/env python3
"""Nine-point, training-only EDA for synthetic retail footfall.

Usage:
  python eda_selected_nine.py --train train_600.csv --out output
Only the supplied training CSV is opened. No model fitting, no target lags.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import calendar
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import kruskal, pointbiserialr

ORIGINAL_COLUMNS = ["Date", "Day of Week", "Weather", "holiday_flag", "Promotion", "Customer number"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WEATHER = ["Sunny", "Cloudy", "Rain", "Snow", "Storm"]
COLORS = {"navy": "#17314A", "teal": "#0E867B", "gray": "#677888", "yellow": "#E8B15A", "pale": "#E9F1F4"}


def eta_squared(frame: pd.DataFrame, cat: str, target: str = "Customer number") -> float:
    avg = frame[target].mean()
    ss_between = sum(len(g) * (g[target].mean() - avg) ** 2 for _, g in frame.groupby(cat, observed=True))
    ss_total = ((frame[target] - avg) ** 2).sum()
    return float(ss_between / ss_total) if ss_total else float('nan')


def fmt_num(n: float) -> str:
    return f"{n:,.2f}"


def bar_plot(labels: list[str], vals: list[float], path: Path, ylabel: str, title: str,
             n_labels: list[int] | None = None, decimals: int = 0) -> None:
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    fig.patch.set_facecolor('white')
    bars = ax.bar(labels, vals, color=COLORS['teal'], width=.66)
    ax.set_title(title, fontweight='semibold', fontsize=14, color=COLORS['navy'], pad=16)
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', alpha=.14)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(vals) * 1.18)
    for j, (bar, val) in enumerate(zip(bars, vals)):
        count = f" | n={n_labels[j]}" if n_labels else ""
        ax.text(bar.get_x() + bar.get_width()/2, val + max(vals)*.018,
                f"{val:,.{decimals}f}{count}", ha='center', va='bottom', fontsize=9, color=COLORS['navy'])
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches='tight')
    plt.close(fig)


def tabulate(header: list[str], rows: list[list[object]]) -> str:
    return '| ' + ' | '.join(header) + ' |\n' + '| ' + ' | '.join(['---']*len(header)) + ' |\n' + ''.join('| ' + ' | '.join(map(str, row)) + ' |\n' for row in rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train', type=Path, default=Path(__file__).with_name('train_600.csv'))
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    output = args.out.resolve()
    figures = output / 'figures'
    tables = output / 'tables'
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    # Only training data are read. No full archive, validation, or test files.
    original = pd.read_csv(args.train)
    if original.columns.tolist() != ORIGINAL_COLUMNS:
        raise ValueError(f"Unexpected data columns: {original.columns.tolist()}")
    data = original.copy()
    data['Date'] = pd.to_datetime(data['Date'], errors='raise')
    if len(data) != 600 or data['Date'].min() != pd.Timestamp('2023-12-01') or data['Date'].max() != pd.Timestamp('2025-07-22'):
        raise ValueError('This analysis must be run on the original 600-row chronological training split')
    if not data['Date'].is_unique or not data['Date'].is_monotonic_increasing:
        raise ValueError('Training dates must be unique and chronological')
    if not set(data['Weather'].dropna().unique()).issubset(set(WEATHER)):
        raise ValueError('Unexpected weather categories')
    if not data['Customer number'].dropna().ge(0).all():
        raise ValueError('Negative customer counts present')
    if not data['Promotion'].dropna().isin([0,1]).all() or not data['holiday_flag'].dropna().isin([0,1]).all():
        raise ValueError('Unexpected flag values')

    data['is_weekend'] = data['Date'].dt.dayofweek >= 5
    data['month'] = data['Date'].dt.month
    data['is_closed_observed'] = data['Customer number'].eq(0)
    op = data.loc[~data['is_closed_observed']].copy()
    op['required_staff'] = np.ceil(op['Customer number'] / 90).astype(int)
    sha256 = hashlib.sha256(args.train.read_bytes()).hexdigest()

    # 1: closure and data checks
    quality = {
        'rows': len(data), 'columns': len(ORIGINAL_COLUMNS),
        'missing_values': int(data[ORIGINAL_COLUMNS].isna().sum().sum()),
        'duplicate_rows': int(data[ORIGINAL_COLUMNS].duplicated().sum()),
        'duplicate_dates': int(data['Date'].duplicated().sum()),
        'missing_calendar_dates': len(pd.date_range(data['Date'].min(), data['Date'].max()).difference(data['Date'])),
        'incorrect_weekdays': int((data['Day of Week'] != data['Date'].dt.day_name()).sum()),
        'negative_counts': int((data['Customer number'] < 0).sum()),
        'zero_customer_days': int(data['is_closed_observed'].sum()),
        'zero_days_holiday_flagged': int((data['is_closed_observed'] & data['holiday_flag'].eq(1)).sum()),
        'holiday_flagged_open_days': int((~data['is_closed_observed'] & data['holiday_flag'].eq(1)).sum()),
        'operating_days': len(op),
        'sha256_train_file': sha256
    }
    assert quality['zero_customer_days'] == quality['zero_days_holiday_flagged'] == 13
    assert quality['missing_values'] == quality['duplicate_rows'] == quality['missing_calendar_dates'] == 0
    pd.DataFrame([quality]).to_csv(tables/'01_quality_checks.csv', index=False)

    # 2: quantiles, all calendar days vs operational days
    quant = pd.DataFrame([
      {'Population':'All 600 training days','N':len(data),'Q1 (25%)':data['Customer number'].quantile(.25),'Median (50%)':data['Customer number'].median(),'Q3 (75%)':data['Customer number'].quantile(.75)},
      {'Population':'Operating days only','N':len(op),'Q1 (25%)':op['Customer number'].quantile(.25),'Median (50%)':op['Customer number'].median(),'Q3 (75%)':op['Customer number'].quantile(.75)}
    ])
    quant.to_csv(tables/'02_footfall_quartiles.csv', index=False)

    # 3: weather frequency in all days and association with customers on operating days
    freq = data.groupby('Weather').size().reindex(WEATHER, fill_value=0)
    wf = op.groupby('Weather')['Customer number'].agg(['size','mean']).reindex(WEATHER)
    weather = pd.DataFrame({
       'Weather': WEATHER,
       'All training days': freq.values,
       'Share of all days (%)': (100*freq/len(data)).values,
       'Operating days': wf['size'].astype(int).values,
       'Mean customers (open)': wf['mean'].values,
       'Difference from Sunny (open)': (wf['mean']-wf.loc['Sunny','mean']).values,
    })
    weather.to_csv(tables/'03_weather_frequency_vs_demand.csv', index=False)
    fig, axes = plt.subplots(1,2,figsize=(12.4,4.5), gridspec_kw={'width_ratios':[1,1.2]})
    for ax in axes: ax.grid(axis='y',alpha=.12); ax.set_axisbelow(True); ax.spines[['top','right']].set_visible(False)
    axes[0].bar(weather['Weather'], weather['All training days'], color=COLORS['gray'])
    axes[0].set_title('Weather frequency (all 600 training days)',fontsize=11,fontweight='semibold')
    axes[0].set_ylabel('Number of days')
    axes[1].bar(weather['Weather'], weather['Mean customers (open)'], color=COLORS['teal'])
    axes[1].set_ylim(0, 1260)
    axes[1].set_title('Mean footfall by weather (operating days only)',fontsize=11,fontweight='semibold')
    axes[1].set_ylabel('Mean customers per operating day')
    for ax, values in [(axes[0],weather['All training days']), (axes[1],weather['Mean customers (open)'])]:
       for j,x in enumerate(values): ax.text(j, x+ (9 if ax==axes[0] else 25),f'{x:,.0f}', ha='center',fontsize=9)
    fig.tight_layout(w_pad=2.6)
    fig.savefig(figures/'03_weather_distribution_and_footfall.png', dpi=170,bbox_inches='tight')
    plt.close(fig)

    # 4: categorical relationships; use η² rather than Pearson on arbitrary category codes
    group_specs = [('Day of week','Day of Week'),('Weekend indicator','is_weekend'),('Month','month'),('Promotion','Promotion')]
    assoc_rows = []
    for label,col in group_specs:
        groups = [g['Customer number'].to_numpy() for _,g in op.groupby(col)]
        stat,pvalue = kruskal(*groups)
        rpb = pointbiserialr(op[col].astype(int),op['Customer number']).statistic if col in ('is_weekend','Promotion') else np.nan
        assoc_rows.append({'Variable':label,'eta_squared':eta_squared(op,col),'kruskal_H':stat,'kruskal_p_naive':pvalue,'point_biserial_r':rpb})
    assoc = pd.DataFrame(assoc_rows)
    assoc.to_csv(tables/'04_categorical_associations.csv',index=False)
    weekdays = op.groupby('Day of Week')['Customer number'].agg(['size','mean']).reindex(WEEKDAYS).reset_index()
    weekdays.to_csv(tables/'04_weekday_means.csv',index=False)
    bar_plot(WEEKDAYS,weekdays['mean'].tolist(),figures/'04_weekday_mean_footfall.png',
             'Mean customers per operating day','Weekday association with footfall', weekdays['size'].tolist())

    # 5-6 weekend and promotion comparisons
    wm = op.groupby('is_weekend')['Customer number'].agg(['size','mean']).reindex([False,True])
    pm = op.groupby('Promotion')['Customer number'].agg(['size','mean']).reindex([0,1])
    wkdiff = float(wm.loc[True,'mean']-wm.loc[False,'mean'])
    prdiff = float(pm.loc[1,'mean']-pm.loc[0,'mean'])
    pd.DataFrame([{'Day_type':'Weekday','Operating_days':int(wm.loc[False,'size']),'Mean_customers':wm.loc[False,'mean']},
                  {'Day_type':'Weekend','Operating_days':int(wm.loc[True,'size']),'Mean_customers':wm.loc[True,'mean']}]).to_csv(tables/'05_weekday_vs_weekend.csv',index=False)
    pd.DataFrame([{'Promotion':k,'Operating_days':int(pm.loc[k,'size']),'Mean_customers':pm.loc[k,'mean']} for k in [0,1]]).to_csv(tables/'06_promotion_comparison.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.3))
    for ax in axes: ax.grid(axis='y',alpha=.12); ax.set_axisbelow(True); ax.spines[['top','right']].set_visible(False)
    for ax,labels,vals,subtitle in [
        (axes[0],['Weekdays','Weekends'],wm['mean'].values,'Weekend vs weekday'),
        (axes[1],['No promotion','Promotion'],pm['mean'].values,'Promotion vs no promotion')]:
        ax.bar(labels, vals, color=[COLORS['gray'],COLORS['teal']], width=.55)
        ax.set_ylim(0,1600)
        ax.set_ylabel('Mean customers / operating day')
        ax.set_title(subtitle,fontsize=12,fontweight='semibold')
        for j,v in enumerate(vals): ax.text(j,v+35,f'{v:,.2f}',ha='center',fontsize=10)
    fig.tight_layout(w_pad=3)
    fig.savefig(figures/'05_06_weekend_and_promotion.png',dpi=170,bbox_inches='tight')
    plt.close(fig)

    # 7: global high outliers, 3 standard deviations AND MAD >3.5
    mu=op['Customer number'].mean(); sd=op['Customer number'].std(ddof=1)
    med=op['Customer number'].median(); mad=(op['Customer number']-med).abs().median()
    scored=op.copy()
    scored['z_score']=(op['Customer number']-mu)/sd
    scored['robust_z']=.6745*(op['Customer number']-med)/mad
    strongest=scored.loc[(scored['z_score'].abs()>3)&(scored['robust_z'].abs()>3.5)].sort_values('Customer number',ascending=False)
    strongest[['Date','Day of Week','Weather','Promotion','Customer number','z_score','robust_z']].to_csv(tables/'07_six_global_outliers.csv',index=False,date_format='%Y-%m-%d')
    assert len(strongest)==6 and strongest['Promotion'].eq(1).all() and strongest['is_weekend'].all()

    # 8: monthly means for operating days
    monthly=op.groupby('month')['Customer number'].agg(['size','mean']).reindex(range(1,13)).reset_index()
    monthly['Month']=monthly['month'].apply(lambda i: calendar.month_name[i])
    monthly[['Month','size','mean']].rename(columns={'size':'Operating days','mean':'Mean customers'}).to_csv(tables/'08_monthly_mean_footfall.csv',index=False)
    fig, ax=plt.subplots(figsize=(11.2,4.9))
    fig.patch.set_facecolor('white')
    x=np.arange(12)
    ax.plot(x,monthly['mean'],marker='o',markersize=7,lw=2.4,color=COLORS['teal'])
    ax.fill_between(x, monthly['mean'].min()-70, monthly['mean'], color=COLORS['teal'],alpha=.07)
    ax.set_ylim(575,1370)
    ax.set_xticks(x,[calendar.month_abbr[i] for i in range(1,13)])
    ax.set_ylabel('Mean customers per operating day')
    ax.set_title('Monthly operating-day mean footfall — training split only',fontsize=14,fontweight='semibold',color=COLORS['navy'])
    ax.grid(axis='y',alpha=.13); ax.spines[['top','right']].set_visible(False)
    for i,(v,n) in enumerate(zip(monthly['mean'],monthly['size'])):
        ax.annotate(f'{v:,.0f}\n(n={n})',(i,v),xytext=(0,12),textcoords='offset points',ha='center',fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figures/'08_monthly_operating_day_footfall.png',dpi=170,bbox_inches='tight')
    plt.close(fig)

    # 9: staffing target, using only observed actual demand (diagnostic; not feature)
    required = op['required_staff']
    near_boundary = op['Customer number'].mod(90).apply(lambda r: min(r,90-r)<=10)
    staffing = {
       'operating_days':len(op), 'employees_per_customers':90,
       'mean_required_staff':float(required.mean()), 'median_required_staff':float(required.median()),
       'min_required_staff':int(required.min()), 'max_required_staff':int(required.max()),
       'share_within_10_customers_of_staff_boundary_pct':float(100*near_boundary.mean()),
       'weekend_mean_required_staff':float(op.loc[op['is_weekend'],'required_staff'].mean()),
       'weekday_mean_required_staff':float(op.loc[~op['is_weekend'],'required_staff'].mean())
    }
    pd.DataFrame([staffing]).to_csv(tables/'09_staffing_diagnostics.csv',index=False)

    # A nine-section, reproducible report. No other EDA topics are introduced.
    lines = [
      '# Exploratory Data Analysis — Retail Customer Footfall',
      '',
      '**Scope:** First 600 chronological observations of the synthetic 1,000-day dataset (December 1, 2023–July 22, 2025). The analysis uses `train_600.csv` only. It does not access validation/test data, create demand lags or rolling averages, or train any models.',
      '',
      '## 1. Zero customer counts, missingness, and likely store closures',
      '',
      f"The training dataset has **{len(data)} rows and six original variables**, with **{quality['missing_values']} missing values**, **{quality['duplicate_rows']} duplicate records**, and **{quality['duplicate_dates']} duplicate dates**. There are no missing calendar dates, invalid weekday labels, or negative customer counts.",
      '',
      f"`Customer number` equals **0 on {quality['zero_customer_days']} dates**. All {quality['zero_days_holiday_flagged']} of these dates have `holiday_flag=1`, supporting the interpretation that they are **store-closure days rather than missing observations or ordinary zero-demand days**. They are retained in the raw dataset, but demand-pattern summaries below use **{len(op)} operating days**. Importantly, another **{quality['holiday_flagged_open_days']} holiday-flagged dates** have nonzero demand, so a holiday flag alone cannot be treated as a closure indicator. Closure status should be sourced from a calendar available before forecasting, not created from future observed demand.",
      '',
      '## 2. Quartiles and median customer footfall',
      '',
      tabulate(['Population','N','Q1 (25th percentile)','Median (50th percentile)','Q3 (75th percentile)'],
        [[row['Population'],int(row['N']),fmt_num(row['Q1 (25%)']),fmt_num(row['Median (50%)']),fmt_num(row['Q3 (75%)'])] for _,row in quant.iterrows()]),
      '',
      'For ordinary operating-day demand, the middle 50% of daily customer counts lie between **737 and 1,110**, with a median of **884 customers**. The all-day quartiles are shown separately so the effect of closures is transparent.',
      '',
      '## 3. Weather distribution and customer footfall',
      '',
      tabulate(['Weather','Days (all 600)','Share (%)','Operating days','Mean customers (open)','Compared with Sunny'],
       [[r['Weather'],int(r['All training days']),f"{r['Share of all days (%)']:.2f}%",int(r['Operating days']),f"{r['Mean customers (open)']:,.2f}",
          'Reference' if r['Weather']=='Sunny' else f"{r['Difference from Sunny (open)']:+,.2f}"] for _,r in weather.iterrows()]),
      '',
      '![Training weather frequency and open-day footfall](figures/03_weather_distribution_and_footfall.png)',
      '',
      f"Sunny days have the largest observed mean footfall (**{wf.loc['Sunny','mean']:,.2f}**) and Storm days the lowest (**{wf.loc['Storm','mean']:,.2f}**). Weather explains approximately **{eta_squared(op,'Weather'):.1%}** of observed operating-day variation as a simple one-variable group association. This is not causal evidence: weather also varies by season, and the Storm group has only **19 days**. Forecast models must use next-day weather *forecasts*, not the subsequently observed weather.",
      '',
      '## 4. Associations: weekday, weekend, month, and promotion',
      '',
      'These are categorical predictors. We report **η² (eta-squared)**, the proportion of observed operating-day footfall variance separated by group means. It is an association measure, not a signed Pearson correlation or a causal effect. For binary indicators, a signed point-biserial correlation is also reported.',
      '',
      tabulate(['Predictor','η²','Signed point-biserial r','Reading'],[
         ['Day of week',f"{assoc.iloc[0]['eta_squared']:.3f}",'Not applicable','Strong differences across weekdays'],
         ['Weekend indicator',f"{assoc.iloc[1]['eta_squared']:.3f}",f"{assoc.iloc[1]['point_biserial_r']:+.3f}",'Higher footfall on weekends'],
         ['Month',f"{assoc.iloc[2]['eta_squared']:.3f}",'Not applicable','Substantial monthly variation'],
         ['Promotion',f"{assoc.iloc[3]['eta_squared']:.3f}",f"{assoc.iloc[3]['point_biserial_r']:+.3f}",'Higher footfall on promotional days'],
      ]),
      '',
      '![Operating-day footfall by weekday](figures/04_weekday_mean_footfall.png)',
      '',
      'Day of week shows the strongest of these four associations. Weekday and weekend variables are partly redundant because `is_weekend` is deterministically derived from the date/weekday. Monthly values summarize an incomplete 20-month training period; they are descriptive rather than evidence of stable multi-year seasonality.',
      '',
      '## 5. Weekend versus weekday demand',
      '',
      tabulate(['Group','Operating days','Mean customers'],[
          ['Weekdays',int(wm.loc[False,'size']),f"{wm.loc[False,'mean']:,.2f}"],
          ['Weekends',int(wm.loc[True,'size']),f"{wm.loc[True,'mean']:,.2f}"],
      ]),
      '',
      f"Across operating days, **weekends averaged {wkdiff:,.2f} more customers than weekdays**. This substantial difference supports calendar-aware demand features, although it does not establish why shopping patterns differ.",
      '',
      '## 6. Promotion versus non-promotion demand',
      '',
      tabulate(['Group','Operating days','Mean customers'],[
         ['No promotion',int(pm.loc[0,'size']),f"{pm.loc[0,'mean']:,.2f}"],
         ['Promotion active',int(pm.loc[1,'size']),f"{pm.loc[1,'mean']:,.2f}"],
      ]),
      '',
      f"Promotional operating days averaged **{pm.loc[1,'mean']:,.2f} customers**, compared with **{pm.loc[0,'mean']:,.2f}** on non-promotional days: an unadjusted difference of **+{prdiff:,.2f} customers**. Promotions may be scheduled on already busy dates; this association is not a randomized causal estimate.",
      '',
      '![Weekends and promotions: comparative operating-day demand](figures/05_06_weekend_and_promotion.png)',
      '',
      '## 7. Six most extreme high-demand observations',
      '',
      f"Using both **|Z-score| > 3** and **|robust MAD Z-score| > 3.5**, **{len(strongest)} high-demand observations** were flagged:",
      '',
      tabulate(['Date','Weekday','Weather','Promotion','Customers'],
          [[r['Date'].strftime('%Y-%m-%d'),r['Day of Week'],r['Weather'],'Yes',f"{r['Customer number']:,}"] for _,r in strongest.iterrows()]),
      '',
      'All six observations occurred on **promotional weekends**. Their calendar context makes unusually high synthetic demand plausible. No independent evidence establishes a recording error, so these observations should **not be deleted solely for being extreme**. They matter for peak-demand staffing.',
      '',
      '## 8. Monthly operating-day customer averages',
      '',
      tabulate(['Month','Operating days','Mean customers'],
        [[r['Month'],int(r['size']),f"{r['mean']:,.2f}"] for _,r in monthly.iterrows()]),
      '',
      '![Monthly operating-day average customer demand](figures/08_monthly_operating_day_footfall.png)',
      '',
      f"**December has the highest mean ({monthly.loc[monthly['month']==12,'mean'].iloc[0]:,.2f})** and **January the lowest ({monthly.loc[monthly['month']==1,'mean'].iloc[0]:,.2f})**. August–November each appear only once in the training window, so monthly observations should not be generalized into a stable yearly trend without additional data.",
      '',
      '## 9. Operational implications for staffing',
      '',
      '**Diagnostic staffing rule:** one employee required for every 90 customers, rounded up (`ceil(customers / 90)`). Calculations use actual operating-day customer counts, not model forecasts.',
      '',
      tabulate(['Diagnostic','Training-only result','Implication'],[
         ['Operating days',int(staffing['operating_days']),'Closures are excluded from headcount summaries'],
         ['Average required staff',f"{staffing['mean_required_staff']:.2f}",'Typical daily staffing magnitude'],
         ['Median required staff',f"{staffing['median_required_staff']:.0f}",'Half of operating days require at most this many'],
         ['Minimum required staff',int(staffing['min_required_staff']),'Lower observed operating-day demand'],
         ['Maximum required staff',int(staffing['max_required_staff']),'High-demand days need much more capacity'],
         ['Weekday mean required staff',f"{staffing['weekday_mean_required_staff']:.2f}",'Weekday reference for staffing planning'],
         ['Weekend mean required staff',f"{staffing['weekend_mean_required_staff']:.2f}",'Greater demand generally increases weekend staffing'],
         ['Near staffing threshold (±10 customers)',f"{staffing['share_within_10_customers_of_staff_boundary_pct']:.2f}%",'Even small demand errors can change the integer staff requirement'],
      ]),
      '',
      'For later operational evaluation (not performed here), retain the terminology **Total Missing Staff** and **Total Excess Staff** as cumulative daily headcount shortfalls/surpluses, and the assumed loss of **$100 per missing employee-day** versus **$40 per excess employee-day**. None of these operational targets were used as predictive features.',
      '',
      '*All findings describe the synthetic training data only. No models were trained, no test or validation targets were read, and no historical-demand lag/rolling predictors were constructed.*',
    ]
    (output/'EDA_REPORT_SELECTED_NINE.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    details = {
       'source':str(args.train.name),'sha256':sha256,'quality':quality,
       'quartiles':quant.to_dict(orient='records'),
       'weather':weather.to_dict(orient='records'),
       'associations':assoc.where(pd.notna(assoc),None).to_dict(orient='records'),
       'weekend_mean_difference':wkdiff, 'promotion_mean_difference':prdiff,
       'extreme_observations':strongest[['Date','Customer number','Promotion','is_weekend']].assign(Date=lambda df:df['Date'].dt.strftime('%Y-%m-%d')).to_dict(orient='records'),
       'monthly':monthly.to_dict(orient='records'), 'staffing':staffing
    }
    (output/'metrics_selected_nine.json').write_text(json.dumps(details,indent=2,default=str),encoding='utf-8')
    print('SUCCESS: nine-section report, figures, tables and metrics written to', output)
    print('Weather counts:',freq.to_dict(), 'Weekend delta:',wkdiff, 'Promotion delta:',prdiff)
    print('Association η²:', [(row['Variable'],round(row['eta_squared'],4)) for _,row in assoc.iterrows()])
    print('Staffing:',staffing)

if __name__ == '__main__':
    main()
