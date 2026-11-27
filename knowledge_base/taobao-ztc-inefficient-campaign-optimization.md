# 淘宝直通车 (Taobao ZTC) Inefficient Campaign Optimization Rules

Platform: 淘宝直通车 (Taobao ZTC) — search & keyword advertising.

## Low-efficiency campaign criteria
A campaign is flagged as "inefficient" when any of the following holds:
1. **High spend, zero conversions**: cumulative spend ≥ $500 with 0 conversions (wasted spend);
2. **CPA over threshold**: campaign CPA ≥ 2× the category / platform median CPA;
3. **CTR too low**: keyword click-through rate significantly below the category average (e.g. below 50% of the average);
4. **CVR drop**: last-3-day conversion rate down > 50% vs. the prior 4 days.

## Optimization actions
### 1. Pause to stop losses (severe)
- Applies to: high spend with zero conversions, or CPA > 3× median sustained for 3+ days.
- Action: pause the campaign and reallocate budget to efficient campaigns.

### 2. Lower bid / budget (moderate)
- Applies to: CPA at 2–3× the median.
- Action: lower bids 20%–30%, or cut the daily budget by 30%.

### 3. Keyword optimization (moderate)
- Applies to: low CTR and poor click quality.
- Action: remove underperforming keywords, weight exact-match keywords higher, add negative keywords.

### 4. Dayparting (lighter)
- Applies to: CPA slightly over threshold (1.5–2× median).
- Action: reduce bid adjustments during low-efficiency hours and shift budget toward high-efficiency hours.

## Scaling rules (efficient campaigns)
- When campaign CPA ≤ 0.6× the median and the budget is exhausted: scale up 20%–30%.

## Alert thresholds (AdPilot built-in)
| Signal | Threshold | Suggested action |
|--------|-----------|------------------|
| No conversions & spend ≥ $500 | Critical | Pause campaign |
| CPA ≥ 2× median & spend ≥ $500 | Critical | Cut budget 30% |
| CPA ≥ 1.5× median | Warning | Cut budget 15% |
| CPA ≤ 0.6× median & budget exhausted | Highlight | Scale up 20% |
