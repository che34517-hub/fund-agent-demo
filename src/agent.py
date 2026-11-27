"""Core logic: load data -> apply RAG rules -> call the LLM -> produce a Daily Executive Brief and structured strategy recommendations.

When LLM_API_KEY / OPENAI_API_KEY / DEEPSEEK_API_KEY is not configured, it automatically falls back
to a built-in rule engine so the MVP works out of the box.
"""
from __future__ import annotations

import csv
import json
import os
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import rag
from .schemas import ActionType, PLATFORM_NAMES, StrategyAction, StrategyPlan

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_PATH = DATA_DIR / "mock_ads_7d.csv"
APPROVAL_PATH = DATA_DIR / "approvals.csv"

# ---- LLM config (OpenAI-compatible protocol, defaults to DeepSeek, overridable via env vars) ----
LLM_API_KEY = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL") or os.getenv("DEEPSEEK_BASE_URL")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")


# --------------------------------------------------------------------------- #
# Data loading & aggregation
# --------------------------------------------------------------------------- #
def _safe_ratio(num, den) -> np.ndarray:
    """Safe division: return NaN when the denominator is 0 (avoid inf)."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = num / den
    return np.where(den > 0, ratio, np.nan)


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"]).copy(deep=True)


def platform_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate core metrics by platform over the last N days."""
    g = (
        df.groupby(["platform", "platform_name"], as_index=False)
        .agg(
            plan_count=("plan_id", "nunique"),
            spend=("spend", "sum"),
            impressions=("impressions", "sum"),
            clicks=("clicks", "sum"),
            conversions=("conversions", "sum"),
        )
    )
    g["ctr"] = _safe_ratio(g["clicks"], g["impressions"])
    g["cvr"] = _safe_ratio(g["conversions"], g["clicks"])
    g["cpa"] = _safe_ratio(g["spend"], g["conversions"])
    return g


def plan_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate core metrics at campaign level over the last N days."""
    g = (
        df.groupby(["platform", "platform_name", "plan_id", "plan_name", "audience_id"], as_index=False)
        .agg(
            days=("date", "nunique"),
            spend=("spend", "sum"),
            impressions=("impressions", "sum"),
            clicks=("clicks", "sum"),
            conversions=("conversions", "sum"),
        )
    )
    g["ctr"] = _safe_ratio(g["clicks"], g["impressions"])
    g["cvr"] = _safe_ratio(g["conversions"], g["clicks"])
    g["cpa"] = _safe_ratio(g["spend"], g["conversions"])
    return g


# --------------------------------------------------------------------------- #
# Diagnostics (rule engine)
# --------------------------------------------------------------------------- #
def detect_anomalies(df: pd.DataFrame) -> list[dict]:
    """Identify anomalies for the diagnostic alert cards and the LLM prompt."""
    anomalies: list[dict] = []
    plan_df = plan_summary(df)
    median = plan_df.groupby("platform")["cpa"].median()

    # 1) Campaign level: high spend with no conversions / CPA over threshold
    for _, row in plan_df.iterrows():
        cpa = row["cpa"]
        med = median.get(row["platform"])
        base = {"platform": row["platform"], "platform_name": row["platform_name"], "plan_ids": [row["plan_id"]]}

        if row["conversions"] == 0 and row["spend"] >= 500:
            anomalies.append({
                **base,
                "level": "critical",
                "title": f"High spend, zero conversions: {row['plan_name']}",
                "detail": f"Spent ${row['spend']:,.0f} with 0 conversions — recommend pausing to stop the bleeding.",
            })
            continue
        if pd.isna(cpa) or pd.isna(med):
            continue
        ratio = cpa / med if med > 0 else float("inf")
        if ratio >= 2.0 and row["spend"] >= 500:
            anomalies.append({
                **base,
                "level": "critical",
                "title": f"CPA anomaly: {row['plan_name']}",
                "detail": f"CPA ${cpa:.1f} is {ratio:.1f}× the platform median (${med:.1f}) — recommend cutting budget by 30%.",
            })
        elif ratio >= 1.5 and row["spend"] >= 500:
            anomalies.append({
                **base,
                "level": "warning",
                "title": f"Elevated CPA: {row['plan_name']}",
                "detail": f"CPA ${cpa:.1f} is {ratio:.1f}× the platform median (${med:.1f}) — recommend cutting budget by 15%.",
            })

    # 2) Conversion drop: last-3-day average vs. prior period down > 50%
    df_sorted = df.sort_values("date")
    for (platform, plan_id), g in df_sorted.groupby(["platform", "plan_id"]):
        if g["spend"].sum() < 500:
            continue
        g = g.sort_values("date")
        recent = float(g.tail(3)["conversions"].mean())
        prior = float(g.head(max(0, len(g) - 3))["conversions"].mean())
        if prior > 0 and recent < prior * 0.5:
            drop = 1 - recent / prior
            plan_name = g["plan_name"].iloc[0]
            plat_name = g["platform_name"].iloc[0]
            anomalies.append({
                "platform": platform,
                "platform_name": plat_name,
                "plan_ids": [plan_id],
                "level": "warning",
                "title": f"Conversion drop: {plan_name}",
                "detail": f"Avg {recent:.1f} conversions/day over the last 3 days vs {prior:.1f} prior — down {drop:.0%}. Check creative fatigue / audience decay.",
            })

    # 3) Audience overlap: multiple active campaigns on the same platform share one audience
    grouped = plan_df[plan_df["audience_id"].ne("")].groupby(["platform", "audience_id"])
    for (platform, audience_id), group in grouped:
        if len(group) < 2:
            continue
        plat_name = group["platform_name"].iloc[0]
        plan_names = ", ".join(group["plan_name"].tolist())
        anomalies.append({
            "platform": platform,
            "platform_name": plat_name,
            "plan_ids": group["plan_id"].tolist(),
            "level": "info",
            "title": f"Audience overlap: {len(group)} campaigns share audience {audience_id}",
            "detail": f"Involving {plan_names} — they cannibalize each other; recommend differentiating targeting or bids.",
        })

    order = {"critical": 0, "warning": 1, "info": 2}
    anomalies.sort(key=lambda a: order[a["level"]])
    return anomalies


# --------------------------------------------------------------------------- #
# LLM call
# --------------------------------------------------------------------------- #
def _get_client():
    if not LLM_API_KEY:
        return None, None
    try:
        from openai import OpenAI
    except ImportError:
        return None, None
    kwargs = {"api_key": LLM_API_KEY}
    if LLM_BASE_URL:
        kwargs["base_url"] = LLM_BASE_URL
    return OpenAI(**kwargs), LLM_MODEL


def call_llm(system: str, user: str) -> dict | None:
    """Call an OpenAI-compatible endpoint and require a JSON object; return None on failure to fall back to rules."""
    client, model = _get_client()
    if client is None:
        return None
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.3,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content
        return json.loads(content)
    except Exception as exc:  # noqa: BLE001
        print(f"[LLM] call/parse failed, falling back to rule engine: {exc}")
        return None


def _new_plan_id() -> str:
    return f"SP-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"


def _build_messages(plan_df, platform_df, anomalies, rules_text, report_date) -> tuple[str, str]:
    system = (
        "You are AdPilot's Performance Marketing Director, an expert in cross-border e-commerce "
        "advertising across Google Ads, TikTok Ads, Meta Ads, and Amazon Ads.\n"
        "Given campaign data, detected anomalies, and platform best-practice rules, produce a concise "
        "Daily Executive Brief plus structured, actionable strategy recommendations.\n"
        "Hard requirements:\n"
        "1. Output a single valid JSON object only — no markdown code fences or commentary.\n"
        "2. The JSON must strictly conform to the provided JSON Schema.\n"
        "3. action_type must use only the English enum values listed in the schema.\n"
        "4. adjustment_ratio must be within [-1, 1]: -1 = pause/full reduction, 0 = no change, positive = scale up.\n"
        "5. Each recommendation's adjustment_reason must be specific and actionable.\n"
    )
    schema = StrategyPlan.model_json_schema()
    user = "\n\n".join([
        "# Report date",
        report_date,
        "# Platform overview (cumulative)",
        platform_df.to_json(orient="records", force_ascii=False),
        "# Campaign detail (cumulative)",
        plan_df.to_json(orient="records", force_ascii=False),
        "# Detected anomalies",
        json.dumps(anomalies, ensure_ascii=False, default=str),
        "# Platform best-practice rules (RAG retrieval)",
        rules_text,
        "# Output JSON Schema (strict)",
        json.dumps(schema, ensure_ascii=False),
    ])
    return system, user


# --------------------------------------------------------------------------- #
# Rule-engine fallback
# --------------------------------------------------------------------------- #
def rule_based_strategy(plan_df, platform_df, anomalies, report_date) -> StrategyPlan:
    """Deterministic rule engine used when there is no LLM or the LLM output is invalid."""
    actions: list[StrategyAction] = []
    median = plan_df.groupby("platform")["cpa"].median()
    paused: set[str] = set()

    for _, row in plan_df.iterrows():
        cpa = row["cpa"]
        med = median.get(row["platform"])
        plan_id = row["plan_id"]

        if row["conversions"] == 0 and row["spend"] >= 500:
            paused.add(plan_id)
            actions.append(StrategyAction(
                plan_id=plan_id, plan_name=row["plan_name"], platform=row["platform"],
                action_type=ActionType.PAUSE_PLAN, adjustment_ratio=-1.0,
                adjustment_reason=f"Spent ${row['spend']:,.0f} with 0 conversions — recommend pausing to stop the bleeding.",
                confidence=0.9,
            ))
            continue
        if pd.isna(cpa) or pd.isna(med):
            continue
        ratio = cpa / med if med > 0 else 0.0
        if ratio >= 2.0:
            actions.append(StrategyAction(
                plan_id=plan_id, plan_name=row["plan_name"], platform=row["platform"],
                action_type=ActionType.REDUCE_BUDGET, adjustment_ratio=-0.3,
                adjustment_reason=f"CPA ${cpa:.1f} is {ratio:.1f}× the platform median (${med:.1f}) — recommend cutting budget by 30%.",
                confidence=0.85,
            ))
        elif ratio >= 1.5:
            actions.append(StrategyAction(
                plan_id=plan_id, plan_name=row["plan_name"], platform=row["platform"],
                action_type=ActionType.REDUCE_BUDGET, adjustment_ratio=-0.15,
                adjustment_reason=f"CPA ${cpa:.1f} is {ratio:.1f}× the platform median (${med:.1f}) — recommend cutting budget by 15%.",
                confidence=0.8,
            ))
        elif ratio <= 0.6 and row["spend"] >= 500:
            actions.append(StrategyAction(
                plan_id=plan_id, plan_name=row["plan_name"], platform=row["platform"],
                action_type=ActionType.INCREASE_BUDGET, adjustment_ratio=0.2,
                adjustment_reason=f"CPA ${cpa:.1f} is below the platform median (${med:.1f}) and budget is exhausted — recommend scaling up by 20%.",
                confidence=0.75,
            ))

    # Audience overlap -> adjust targeting (skip campaigns already paused)
    grouped = plan_df[plan_df["audience_id"].ne("")].groupby(["platform", "audience_id"])
    for (platform, audience_id), group in grouped:
        if len(group) < 2:
            continue
        for _, row in group.iterrows():
            if row["plan_id"] in paused:
                continue
            actions.append(StrategyAction(
                plan_id=row["plan_id"], plan_name=row["plan_name"], platform=platform,
                action_type=ActionType.ADJUST_AUDIENCE, adjustment_ratio=0.0,
                adjustment_reason=f"Audience {audience_id} is shared by {len(group)} campaigns, causing cannibalization — recommend differentiating targeting or bids.",
                confidence=0.8,
            ))

    summary = _build_summary(platform_df, anomalies, actions)
    return StrategyPlan(
        plan_id=_new_plan_id(),
        report_date=report_date,
        summary=summary,
        actions=actions,
    )


def _build_summary(platform_df, anomalies, actions) -> str:
    total_spend = float(platform_df["spend"].sum())
    total_conv = int(platform_df["conversions"].sum())
    total_cpa = total_spend / total_conv if total_conv else 0.0
    n_critical = sum(1 for a in anomalies if a["level"] == "critical")
    n_warning = sum(1 for a in anomalies if a["level"] == "warning")
    n_info = sum(1 for a in anomalies if a["level"] == "info")

    parts = [f"Cumulative spend across all platforms ${total_spend:,.0f}, {total_conv:,} conversions, overall CPA ${total_cpa:.1f}."]
    if n_critical or n_warning or n_info:
        parts.append(f"Diagnostics found {n_critical} critical, {n_warning} warning, and {n_info} audience-overlap alerts.")
    if total_conv:
        best = platform_df.loc[platform_df["cpa"].idxmin()]
        if pd.notna(best["cpa"]):
            parts.append(f"Top-performing platform: {best['platform_name']} (CPA ${best['cpa']:.1f}).")
    parts.append(f"Generated {len(actions)} strategy recommendation(s), awaiting approval.")
    return "".join(parts)


# --------------------------------------------------------------------------- #
# Strategy generation entry point
# --------------------------------------------------------------------------- #
def generate_strategy(df: pd.DataFrame | None = None, force_rule_based: bool = False) -> StrategyPlan:
    """Generate the Daily Executive Brief and structured strategies; prefer the LLM, fall back to rules."""
    if df is None:
        df = load_data()

    plan_df = plan_summary(df)
    platform_df = platform_summary(df)
    anomalies = detect_anomalies(df)
    report_date = str(df["date"].max().date())

    query = " ".join(a["title"] for a in anomalies) + " " + " ".join(platform_df["platform_name"].tolist())
    rules = rag.retrieve(query, top_k=2)
    rules_text = rag.format_context(rules)

    plan = None
    if not force_rule_based:
        system, user = _build_messages(plan_df, platform_df, anomalies, rules_text, report_date)
        payload = call_llm(system, user)
        if payload:
            try:
                payload["report_date"] = report_date
                if not payload.get("plan_id"):
                    payload["plan_id"] = _new_plan_id()
                plan = StrategyPlan.model_validate(payload)
            except Exception as exc:  # noqa: BLE001
                print(f"[strategy] schema validation failed, falling back to rule engine: {exc}")
                plan = None

    if plan is None:
        plan = rule_based_strategy(plan_df, platform_df, anomalies, report_date)

    return plan


# --------------------------------------------------------------------------- #
# Approval write-back
# --------------------------------------------------------------------------- #
_APPROVAL_COLUMNS = [
    "approved_at", "strategy_plan_id", "report_date", "platform", "platform_name",
    "plan_id", "plan_name", "action_type", "adjustment_ratio", "adjustment_reason", "status",
]


def write_approvals(plan: StrategyPlan, statuses: dict[int, str]) -> Path | None:
    """Append approved (approved/rejected) strategy actions back to data/approvals.csv."""
    rows = []
    for i, a in enumerate(plan.actions):
        sts = statuses.get(i, "pending")
        if sts == "pending":
            continue
        rows.append({
            "approved_at": datetime.now().isoformat(timespec="seconds"),
            "strategy_plan_id": plan.plan_id,
            "report_date": plan.report_date,
            "platform": a.platform,
            "platform_name": PLATFORM_NAMES.get(a.platform, a.platform),
            "plan_id": a.plan_id,
            "plan_name": a.plan_name,
            "action_type": a.action_type.value,
            "adjustment_ratio": a.adjustment_ratio,
            "adjustment_reason": a.adjustment_reason,
            "status": sts,
        })
    if not rows:
        return None
    need_header = not APPROVAL_PATH.exists()
    with APPROVAL_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_APPROVAL_COLUMNS)
        if need_header:
            writer.writeheader()
        writer.writerows(rows)
    return APPROVAL_PATH


def load_approvals() -> pd.DataFrame:
    if not APPROVAL_PATH.exists():
        return pd.DataFrame(columns=_APPROVAL_COLUMNS)
    return pd.read_csv(APPROVAL_PATH).copy(deep=True)
