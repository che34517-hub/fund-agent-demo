"""Unified advertising metric schema and LLM strategy output model (JSON Schema constrained).

Contains:
- AdMetric: cross-platform unified core metric schema;
- StrategyAction: a single strategy recommendation (campaign ID, action type, adjustment ratio, reason);
- StrategyPlan: the full set of strategies output by the LLM (brief summary + action list).
"""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class Platform(str, Enum):
    GOOGLE_ADS = "google_ads"   # Google Ads
    TIKTOK_ADS = "tiktok_ads"   # TikTok Ads
    META_ADS = "meta_ads"       # Meta Ads
    AMAZON_ADS = "amazon_ads"   # Amazon Ads


PLATFORM_NAMES = {
    Platform.GOOGLE_ADS.value: "Google Ads",
    Platform.TIKTOK_ADS.value: "TikTok Ads",
    Platform.META_ADS.value: "Meta Ads",
    Platform.AMAZON_ADS.value: "Amazon Ads",
}


class ActionType(str, Enum):
    REDUCE_BUDGET = "reduce_budget"          # Reduce budget / bid
    INCREASE_BUDGET = "increase_budget"      # Increase budget
    PAUSE_PLAN = "pause_plan"                # Pause campaign
    ADJUST_AUDIENCE = "adjust_audience"      # Adjust audience targeting
    OPTIMIZE_CREATIVE = "optimize_creative"  # Optimize creative
    NO_ACTION = "no_action"                  # Keep as-is


ACTION_TYPE_NAMES = {
    ActionType.REDUCE_BUDGET.value: "Reduce Budget / Bid",
    ActionType.INCREASE_BUDGET.value: "Increase Budget",
    ActionType.PAUSE_PLAN.value: "Pause Campaign",
    ActionType.ADJUST_AUDIENCE.value: "Adjust Audience Targeting",
    ActionType.OPTIMIZE_CREATIVE.value: "Optimize Creative",
    ActionType.NO_ACTION.value: "No Action",
}


class AdMetric(BaseModel):
    """Core daily metrics for a single ad campaign (cross-platform unified schema)."""

    date: str = Field(..., description="Date in YYYY-MM-DD format")
    platform: str = Field(..., description="Platform identifier, e.g. google_ads / tiktok_ads / meta_ads")
    platform_name: str = Field("", description="Platform display name")
    plan_id: str = Field(..., description="Campaign ID")
    plan_name: str = Field("", description="Campaign name")
    objective: str = Field("", description="Campaign objective / marketing goal")
    audience_id: str = Field("", description="Audience targeting package ID")
    audience_tags: list[str] = Field(default_factory=list, description="Audience tags")
    spend: float = Field(0.0, ge=0.0, description="Spend (USD)")
    impressions: int = Field(0, ge=0, description="Impressions")
    clicks: int = Field(0, ge=0, description="Clicks")
    conversions: int = Field(0, ge=0, description="Conversions")
    ctr: float = Field(0.0, ge=0.0, description="Click-through rate")
    cvr: float = Field(0.0, ge=0.0, description="Conversion rate")
    cpa: float = Field(0.0, ge=0.0, description="Cost per acquisition (USD)")
    gmv: float = Field(0.0, ge=0.0, description="Gross merchandise value / revenue (USD)")
    roi: float = Field(0.0, ge=0.0, description="Return on ad spend / ROI (GMV / spend)")


class StrategyAction(BaseModel):
    """A single structured strategy recommendation: campaign ID + action + ratio + reason."""

    plan_id: str = Field(..., description="Target campaign ID")
    plan_name: str = Field("", description="Campaign name")
    platform: str = Field("", description="Platform identifier")
    action_type: ActionType = Field(..., description="Action type")
    adjustment_ratio: float = Field(
        ...,
        ge=-1.0,
        le=1.0,
        description="Adjustment ratio: -1 = pause / full reduction, 0 = no change, positive = scale up (0.2 = +20%)",
    )
    adjustment_reason: str = Field(..., description="Adjustment reason — must be specific and actionable")
    confidence: float = Field(0.8, ge=0.0, le=1.0, description="Confidence")
    status: Literal["pending", "approved", "rejected"] = Field("pending", description="Approval status")


class StrategyPlan(BaseModel):
    """Full structured strategy output by the LLM (batch ID, brief summary, action list)."""

    plan_id: str = Field(..., description="Strategy batch ID (unique)")
    report_date: str = Field(..., description="Report date YYYY-MM-DD")
    summary: str = Field("", description="Daily executive brief summary")
    actions: list[StrategyAction] = Field(default_factory=list, description="List of strategy actions")
