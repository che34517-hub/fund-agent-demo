"""Generate 7 days of mock ad-campaign data across three platforms (Google Ads / TikTok Ads / Meta Ads).

Deliberately constructed problems (for AdPilot diagnostics and strategy demos):
1. Audience overlap: several TikTok Ads campaigns share one audience package, cannibalizing each other and driving CPA up day over day;
2. CPA anomaly: some campaigns have persistently low conversion rates or a conversion drop, with CPA well above the platform median;
3. Zero-conversion waste: individual campaigns keep spending heavily with zero conversions.

Usage:
    python data/generate_mock_data.py          # run directly to write the CSV
    from data.generate_mock_data import generate_data, write_csv
"""
from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = DATA_DIR / "mock_ads_7d.csv"

# Platform baselines: cpm (cost per thousand impressions / USD), ctr, cvr
PLATFORMS = {
    "google_ads": {"name": "Google Ads", "cpm": 25.0, "ctr": 0.035, "cvr": 0.08},
    "tiktok_ads": {"name": "TikTok Ads", "cpm": 18.0, "ctr": 0.025, "cvr": 0.05},
    "meta_ads": {"name": "Meta Ads", "cpm": 30.0, "ctr": 0.015, "cvr": 0.045},
}

# (platform, plan_id, plan_name, objective, audience_id, audience_tags, base_spend, anomaly)
# anomaly: None | "audience_overlap" | "cpa_high" | "cpa_slump" | "no_conversion" | "high_performer"
PLANS = [
    # Google Ads (search / keyword)
    ("google_ads", "GGL-1001", "Beauty_Brand_Exact", "Brand keyword capture", "AUD-GGL-BEAUTY-BRAND", ["beauty", "brand", "high-intent"], 1200.0, None),
    ("google_ads", "GGL-1002", "Beauty_Longtail_ROI", "Long-tail keyword control", "AUD-GGL-BEAUTY-LONGTAIL", ["beauty", "long-tail"], 900.0, None),
    ("google_ads", "GGL-1003", "Home_Decor_Broad_BidHigh", "Broad keyword scaling", "AUD-GGL-HOME-BROAD", ["home decor", "broad match", "prospecting"], 1500.0, "cpa_high"),
    ("google_ads", "GGL-1004", "Apparel_Seasonal_Slump", "Seasonal keyword acquisition", "AUD-GGL-APPAREL-SEASONAL", ["apparel", "seasonal"], 1100.0, "cpa_slump"),
    ("google_ads", "GGL-1005", "Home_Decor_Broad_NoConv", "Broad keyword test", "AUD-GGL-HOME-TEST", ["home decor", "broad match", "test"], 800.0, "no_conversion"),
    # TikTok Ads (short video / livestream; first three share one audience -> overlap)
    ("tiktok_ads", "TTK-A-101", "Beauty_25-35_Creator", "Livestream traffic", "AUD-FEMALE-25-35", ["female", "25-35", "beauty interest"], 2000.0, "audience_overlap"),
    ("tiktok_ads", "TTK-A-102", "Beauty_25-35_ProductCard", "Catalog sales", "AUD-FEMALE-25-35", ["female", "25-35", "beauty interest"], 1800.0, "audience_overlap"),
    ("tiktok_ads", "TTK-A-103", "Beauty_25-35_LiveRoom", "Live conversion", "AUD-FEMALE-25-35", ["female", "25-35", "beauty interest"], 1600.0, "audience_overlap"),
    ("tiktok_ads", "TTK-B-201", "Apparel_18-24_InFeed", "In-feed seeding", "AUD-FEMALE-18-24", ["female", "18-24", "apparel interest"], 1200.0, None),
    # Meta Ads (social feed / interest)
    ("meta_ads", "META-5001", "Beauty_Interest_Prospecting", "Interest prospecting", "AUD-META-BEAUTY-INTEREST", ["beauty", "interest", "high-intent"], 800.0, None),
    ("meta_ads", "META-5002", "Home_Decor_Feed_Seeding", "Feed seeding", "AUD-META-HOME-FEED", ["home decor", "feed"], 700.0, None),
    ("meta_ads", "META-5003", "Baby_Note_Boost_HighConv", "Post boost", "AUD-META-BABY-NOTE", ["baby care", "post boost"], 600.0, "high_performer"),
]


def _apply_anomaly(anomaly: str | None, day_idx: int, days: int, cpm: float, cvr: float) -> tuple[float, float]:
    """Inject CPM / CVR perturbations by anomaly type to create detectable signals."""
    if anomaly == "audience_overlap":
        # Overlapping campaigns cannibalize each other: CPM climbs daily, CVR declines daily (floor 30%)
        cpm *= 1.0 + 0.12 * day_idx
        cvr *= max(0.3, 1.0 - 0.10 * day_idx)
    elif anomaly == "cpa_high":
        # Persistently inefficient: conversion rate chronically low
        cvr *= 0.2
    elif anomaly == "cpa_slump":
        # Conversion drop: conversion rate collapses in the last three days
        if day_idx >= days - 3:
            cvr *= 0.2
    elif anomaly == "no_conversion":
        cvr = 0.0
    elif anomaly == "high_performer":
        cvr *= 2.5
    return cpm, cvr


def generate_data(days: int = 7, seed: int = 42) -> list[dict]:
    """Generate `days` days of campaign-level daily metric rows."""
    rng = random.Random(seed)
    end = date.today()
    start = end - timedelta(days=days - 1)
    rows: list[dict] = []

    for plan in PLANS:
        (platform, plan_id, plan_name, objective, audience_id,
         audience_tags, base_spend, anomaly) = plan
        cfg = PLATFORMS[platform]

        for day_idx in range(days):
            d = start + timedelta(days=day_idx)
            weekday_factor = 1.0 if d.weekday() < 5 else 0.8  # slightly lower weekend spend
            spend = base_spend * weekday_factor * rng.uniform(0.9, 1.1)

            cpm, cvr = _apply_anomaly(anomaly, day_idx, days, cfg["cpm"], cfg["cvr"])

            impressions = int(spend / cpm * 1000)
            clicks = int(impressions * cfg["ctr"] * rng.uniform(0.9, 1.1))
            conversions = int(clicks * cvr * rng.uniform(0.85, 1.15))

            ctr_val = clicks / impressions if impressions else 0.0
            cvr_val = conversions / clicks if clicks else 0.0
            cpa_val = spend / conversions if conversions else 0.0

            rows.append({
                "date": d.isoformat(),
                "platform": platform,
                "platform_name": cfg["name"],
                "plan_id": plan_id,
                "plan_name": plan_name,
                "objective": objective,
                "audience_id": audience_id,
                "audience_tags": "|".join(audience_tags),
                "spend": round(spend, 2),
                "impressions": impressions,
                "clicks": clicks,
                "conversions": conversions,
                "ctr": round(ctr_val, 5),
                "cvr": round(cvr_val, 5),
                "cpa": round(cpa_val, 2),
            })

    return rows


def write_csv(rows: list[dict], path: Path = OUTPUT_PATH) -> Path:
    """Write detail rows to CSV and return the path."""
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


if __name__ == "__main__":
    data = generate_data()
    out = write_csv(data)
    print(f"Generated {len(data)} mock data rows -> {out}")
