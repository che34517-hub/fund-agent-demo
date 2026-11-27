# 抖音千川 (Douyin Qianchuan) Audience Overlap Guide

Platform: 抖音千川 (Douyin Qianchuan) — short-video & livestream advertising.

## When this applies
When multiple 抖音千川 campaigns run in overlapping time windows with highly overlapping audiences, they cannibalize each other, causing:
- CPM / oCPM bids to be pushed up passively;
- Conversion rate (CVR) to decline and CPA to rise;
- Shorter campaign lifecycles, unstable delivery, and increased wasted spend.

## How to investigate
1. **Audience package overlap check**: compare the audience packages (DMP audiences / behavior-interest targeting) used by each campaign and compute the overlap ratio.
   - Overlap > 60%: high-risk overlap, handle immediately;
   - 30%–60%: medium risk, keep monitoring;
   - < 30%: low risk, can be ignored.
2. **Targeting similarity check**: whether the gender, age, region, and interest-tag combinations are nearly identical.
3. **Schedule & bid comparison**: whether overlapping campaigns compete for the same traffic with similar bids at the same time.

## Optimization actions
- **Differentiate targeting**: split overlapping campaigns into complementary audiences (e.g. female 25-35 / female 35-45 / high-spending male).
- **Differentiate bids**: set stepped bids across campaigns to avoid bidding identically for the same traffic.
- **Split audience packages**: break a large package into several smaller ones, or exclude already-converted audiences to reduce internal competition.
- **Stagger budget & schedule**: assign overlapping campaigns different time windows or budget caps.
- **Merge inefficient campaigns**: if two overlapping campaigns share the same goal, merge them into one campaign to concentrate delivery and avoid internal cannibalization.

## Alert thresholds (AdPilot built-in)
| Signal | Threshold | Suggested action |
|--------|-----------|------------------|
| One audience package shared by ≥2 active campaigns | Trigger "Audience overlap" alert | Adjust audience targeting / differentiate bids |
| Overlapping campaign CPM up > 20% period-over-period | Critical | Differentiate targeting immediately |
| Overlapping campaign CVR down > 30% period-over-period | Critical | Split audience packages or merge campaigns |
