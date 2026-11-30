# Exploratory Data Analysis — Retail Customer Footfall

**Scope:** First 600 chronological observations of the synthetic 1,000-day dataset (December 1, 2023–July 22, 2025). The analysis uses `train_600.csv` only. It does not access validation/test data, create demand lags or rolling averages, or train any models.

## 1. Zero customer counts, missingness, and likely store closures

The training dataset has **600 rows and six original variables**, with **0 missing values**, **0 duplicate records**, and **0 duplicate dates**. There are no missing calendar dates, invalid weekday labels, or negative customer counts.

`Customer number` equals **0 on 13 dates**. All 13 of these dates have `holiday_flag=1`, supporting the interpretation that they are **store-closure days rather than missing observations or ordinary zero-demand days**. They are retained in the raw dataset, but demand-pattern summaries below use **587 operating days**. Importantly, another **5 holiday-flagged dates** have nonzero demand, so a holiday flag alone cannot be treated as a closure indicator. Closure status should be sourced from a calendar available before forecasting, not created from future observed demand.

## 2. Quartiles and median customer footfall

| Population | N | Q1 (25th percentile) | Median (50th percentile) | Q3 (75th percentile) |
| --- | --- | --- | --- | --- |
| All 600 training days | 600 | 727.50 | 875.50 | 1,102.00 |
| Operating days only | 587 | 737.00 | 884.00 | 1,110.00 |


For ordinary operating-day demand, the middle 50% of daily customer counts lie between **737 and 1,110**, with a median of **884 customers**. The all-day quartiles are shown separately so the effect of closures is transparent.

## 3. Weather distribution and customer footfall

| Weather | Days (all 600) | Share (%) | Operating days | Mean customers (open) | Compared with Sunny |
| --- | --- | --- | --- | --- | --- |
| Sunny | 215 | 35.83% | 211 | 1,026.66 | Reference |
| Cloudy | 158 | 26.33% | 154 | 943.81 | -82.85 |
| Rain | 135 | 22.50% | 132 | 910.00 | -116.66 |
| Snow | 73 | 12.17% | 71 | 809.31 | -217.35 |
| Storm | 19 | 3.17% | 19 | 722.37 | -304.30 |


![Training weather frequency and open-day footfall](figures/03_weather_distribution_and_footfall.png)

Sunny days have the largest observed mean footfall (**1,026.66**) and Storm days the lowest (**722.37**). Weather explains approximately **7.8%** of observed operating-day variation as a simple one-variable group association. This is not causal evidence: weather also varies by season, and the Storm group has only **19 days**. Forecast models must use next-day weather *forecasts*, not the subsequently observed weather.

## 4. Associations: weekday, weekend, month, and promotion

These are categorical predictors. We report **η² (eta-squared)**, the proportion of observed operating-day footfall variance separated by group means. It is an association measure, not a signed Pearson correlation or a causal effect. For binary indicators, a signed point-biserial correlation is also reported.

| Predictor | η² | Signed point-biserial r | Reading |
| --- | --- | --- | --- |
| Day of week | 0.460 | Not applicable | Strong differences across weekdays |
| Weekend indicator | 0.343 | +0.586 | Higher footfall on weekends |
| Month | 0.254 | Not applicable | Substantial monthly variation |
| Promotion | 0.140 | +0.374 | Higher footfall on promotional days |


![Operating-day footfall by weekday](figures/04_weekday_mean_footfall.png)

Day of week shows the strongest of these four associations. Weekday and weekend variables are partly redundant because `is_weekend` is deterministically derived from the date/weekday. Monthly values summarize an incomplete 20-month training period; they are descriptive rather than evidence of stable multi-year seasonality.

## 5. Weekend versus weekday demand

| Group | Operating days | Mean customers |
| --- | --- | --- |
| Weekdays | 417 | 834.37 |
| Weekends | 170 | 1,207.92 |


Across operating days, **weekends averaged 373.55 more customers than weekdays**. This substantial difference supports calendar-aware demand features, although it does not establish why shopping patterns differ.

## 6. Promotion versus non-promotion demand

| Group | Operating days | Mean customers |
| --- | --- | --- |
| No promotion | 411 | 871.74 |
| Promotion active | 176 | 1,107.91 |


Promotional operating days averaged **1,107.91 customers**, compared with **871.74** on non-promotional days: an unadjusted difference of **+236.17 customers**. Promotions may be scheduled on already busy dates; this association is not a randomized causal estimate.

![Weekends and promotions: comparative operating-day demand](figures/05_06_weekend_and_promotion.png)

## 7. Six most extreme high-demand observations

Using both **|Z-score| > 3** and **|robust MAD Z-score| > 3.5**, **6 high-demand observations** were flagged:

| Date | Weekday | Weather | Promotion | Customers |
| --- | --- | --- | --- | --- |
| 2024-08-31 | Saturday | Cloudy | Yes | 1,998 |
| 2024-12-21 | Saturday | Snow | Yes | 1,997 |
| 2023-12-30 | Saturday | Sunny | Yes | 1,846 |
| 2024-09-01 | Sunday | Sunny | Yes | 1,842 |
| 2024-12-07 | Saturday | Snow | Yes | 1,824 |
| 2024-08-24 | Saturday | Rain | Yes | 1,819 |


All six observations occurred on **promotional weekends**. Their calendar context makes unusually high synthetic demand plausible. No independent evidence establishes a recording error, so these observations should **not be deleted solely for being extreme**. They matter for peak-demand staffing.

## 8. Monthly operating-day customer averages

| Month | Operating days | Mean customers |
| --- | --- | --- |
| January | 60 | 725.43 |
| February | 57 | 776.25 |
| March | 60 | 816.83 |
| April | 58 | 882.67 |
| May | 60 | 951.15 |
| June | 60 | 996.60 |
| July | 51 | 1,014.43 |
| August | 31 | 1,124.84 |
| September | 29 | 940.28 |
| October | 31 | 928.32 |
| November | 30 | 1,065.10 |
| December | 60 | 1,230.53 |


![Monthly operating-day average customer demand](figures/08_monthly_operating_day_footfall.png)

**December has the highest mean (1,230.53)** and **January the lowest (725.43)**. August–November each appear only once in the training window, so monthly observations should not be generalized into a stable yearly trend without additional data.

## 9. Operational implications for staffing

**Diagnostic staffing rule:** one employee required for every 90 customers, rounded up (`ceil(customers / 90)`). Calculations use actual operating-day customer counts, not model forecasts.

| Diagnostic | Training-only result | Implication |
| --- | --- | --- |
| Operating days | 587 | Closures are excluded from headcount summaries |
| Average required staff | 10.97 | Typical daily staffing magnitude |
| Median required staff | 10 | Half of operating days require at most this many |
| Minimum required staff | 5 | Lower observed operating-day demand |
| Maximum required staff | 23 | High-demand days need much more capacity |
| Weekday mean required staff | 9.76 | Weekday reference for staffing planning |
| Weekend mean required staff | 13.93 | Greater demand generally increases weekend staffing |
| Near staffing threshold (±10 customers) | 24.02% | Even small demand errors can change the integer staff requirement |


For later operational evaluation (not performed here), retain the terminology **Total Missing Staff** and **Total Excess Staff** as cumulative daily headcount shortfalls/surpluses, and the assumed loss of **$100 per missing employee-day** versus **$40 per excess employee-day**. None of these operational targets were used as predictive features.

*All findings describe the synthetic training data only. No models were trained, no test or validation targets were read, and no historical-demand lag/rolling predictors were constructed.*
