"""AdPilot multi-platform advertising AI assistant — Streamlit front-end dashboard.

Features:
- Multi-platform KPI overview (KPIs + charts);
- Platform-level detail (single-channel analysis);
- Smart diagnostic alert cards;
- Strategy approval board (per-action approval + one-click write-back).
"""
from __future__ import annotations

import hashlib
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data.generate_mock_data import OUTPUT_PATH, generate_data, write_csv  # noqa: E402
from src import importer  # noqa: E402
from src.agent import (  # noqa: E402
    LLM_API_KEY,
    LLM_MODEL,
    detect_anomalies,
    generate_strategy,
    load_approvals,
    load_data,
    platform_summary,
    plan_summary,
    write_approvals,
)
from src.schemas import ACTION_TYPE_NAMES, PLATFORM_NAMES  # noqa: E402

st.set_page_config(page_title="AdPilot · Multi-Platform Ads AI Assistant", page_icon="📈", layout="wide")

# ---- Sidebar modern styling: hide native radio dots, full-width rounded card-style nav items ----
NAV_CSS = """
<style>
/* Sidebar overall */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #f8fafd 0%, #f1f4fa 100%);
    border-right: 1px solid #e6ebf3;
}

/* Nav title styled as a small caption */
div[data-testid="stRadio"] > label[data-testid="stWidgetLabel"] {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #8b94a7;
    font-weight: 700;
    margin-bottom: 0.3rem;
}

/* Nav items: full-width rounded light cards */
div[data-testid="stRadio"] div[role="radiogroup"] > label {
    display: flex !important;
    align-items: center;
    width: 100% !important;
    padding: 0.6rem 0.9rem !important;
    margin: 0.22rem 0 !important;
    border-radius: 0.75rem !important;
    background: #f4f6fb !important;
    border: 1px solid #e4e9f3 !important;
    cursor: pointer;
    transition: background 0.18s ease, border-color 0.18s ease,
                box-shadow 0.18s ease, transform 0.18s ease;
}

/* Hide the native radio dot (only the first div containing the radio input, keep the text) */
div[data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child:has(input[type="radio"]) {
    display: none !important;
}

/* Hover effect */
div[data-testid="stRadio"] div[role="radiogroup"] > label:hover {
    background: #eaf0f9 !important;
    border-color: #cdd9ee !important;
    transform: translateX(3px);
}

/* Selected state: light blue highlight + bold */
div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
    background: #dde9fb !important;
    border-color: #a9c7f0 !important;
    box-shadow: 0 3px 10px rgba(66, 105, 178, 0.14);
}

div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) * {
    color: #1d3d73 !important;
    font-weight: 700 !important;
}
</style>
"""
st.markdown(NAV_CSS, unsafe_allow_html=True)

# Unified visual: fixed platform category colors (Okabe-Ito colorblind-friendly, stable order, unaffected by filters)
PLATFORM_ORDER = ["Google Ads", "TikTok Ads", "Meta Ads", "Amazon Ads"]
PALETTE = {
    "Google Ads": "#E69F00",
    "TikTok Ads": "#56B4E9",
    "Meta Ads": "#009E73",
    "Amazon Ads": "#CC79A7",
}
INK = "#3B3B3B"
GRID = "#E4E4E4"

# English column names for detail tables (campaign-level / daily-level share the same mapping)
COL_EN = {
    "platform": "Platform", "platform_name": "Platform Name", "plan_id": "Campaign ID",
    "plan_name": "Campaign Name", "audience_id": "Audience ID", "days": "Days",
    "spend": "Spend", "impressions": "Impressions", "clicks": "Clicks",
    "conversions": "Conversions", "ctr": "CTR", "cvr": "CVR", "cpa": "CPA",
    "gmv": "GMV", "roi": "ROI",
}


def _chart_layout(fig: go.Figure, showlegend: bool = False) -> go.Figure:
    fig.update_layout(
        height=340,
        margin=dict(l=8, r=8, t=28, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK, size=13),
        xaxis=dict(showgrid=False, linecolor=GRID),
        yaxis=dict(gridcolor=GRID, zeroline=False),
        showlegend=showlegend,
        legend=dict(orientation="h", y=1.15, x=0),
    )
    return fig


def _format_ratio(action) -> str:
    if action.action_type.value in {"adjust_audience", "optimize_creative"}:
        return "—"
    return f"{action.adjustment_ratio:+.0%}"


def _actions_frame(actions, statuses) -> pd.DataFrame:
    en_status = {"pending": "Pending", "approved": "Approved", "rejected": "Rejected"}
    rows = []
    for i, a in enumerate(actions):
        rows.append({
            "Campaign": a.plan_name,
            "Platform": PLATFORM_NAMES.get(a.platform, a.platform),
            "Action": ACTION_TYPE_NAMES.get(a.action_type.value, a.action_type.value),
            "Adjustment": _format_ratio(a),
            "Reason": a.adjustment_reason,
            "Confidence": f"{a.confidence:.0%}",
            "Status": en_status[statuses.get(i, "pending")],
        })
    return pd.DataFrame(rows)


def ensure_data() -> None:
    if not OUTPUT_PATH.exists():
        write_csv(generate_data())


@st.cache_data(ttl=60, show_spinner=False)
def get_df() -> pd.DataFrame:
    return load_data()


def _ensure_strategy(view: pd.DataFrame, fingerprint):
    """Generate the strategy on demand (shared by the AI diagnostics and strategy approval pages; cached by fingerprint to avoid duplicate calls)."""
    if "strategy_plan" not in st.session_state or st.session_state.get("_fp") != fingerprint:
        with st.spinner("Generating strategy recommendations…"):
            st.session_state.strategy_plan = generate_strategy(view)
            st.session_state._fp = fingerprint
    return st.session_state.strategy_plan


ensure_data()

# Data source: prefer imported per-platform data (multi-platform merge), otherwise fall back to built-in mock data
uploaded_data = st.session_state.get("uploaded_data") or {}
imported_frames = [
    importer.ensure_writable(r.df) for r in list(uploaded_data.values())
    if isinstance(r, importer.ImportResult) and r.ok and r.df is not None
]
if imported_frames:
    df = importer.ensure_writable(pd.concat(imported_frames, ignore_index=True))
    data_source = "imported"
else:
    df = importer.ensure_writable(get_df())
    data_source = "mock"

# Page nav labels (4 core modules, no settings page)
NAV_OVERVIEW = "📊 Overview"
NAV_PLATFORM = "📈 Platform Detail"
NAV_AI = "🤖 AI Diagnostics"
NAV_STRATEGY = "💡 Strategy Approvals"

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    nav = st.sidebar.radio(
        "🧭 Navigation", [NAV_OVERVIEW, NAV_PLATFORM, NAV_AI, NAV_STRATEGY], key="nav_page"
    )

    st.header("📊 Data")
    platforms_all = sorted(df["platform_name"].unique().tolist())
    selected = st.multiselect("Platform filter", platforms_all, default=platforms_all)

    st.header("📥 Import Ad Data")
    import_platform = st.selectbox(
        "Platform", list(importer.PLATFORM_CODE.keys()), key="import_platform"
    )
    # Per-platform upload widget: switching platform does not reuse the previous platform's file
    uploaded = st.file_uploader(
        "Upload report (CSV / Excel)",
        type=["csv", "xlsx"],
        key=f"import_file_{import_platform}_{st.session_state.get('import_reset', 0)}",
    )
    if uploaded is not None:
        digest = hashlib.md5(uploaded.getvalue()).hexdigest()
        digests = st.session_state.setdefault("_upload_digests", {})
        if digests.get(import_platform) != digest:
            try:
                raw = importer.read_uploaded(uploaded)
                result = importer.check_and_normalize(raw, import_platform)
                result.source_name = getattr(uploaded, "name", "")
            except Exception as exc:  # noqa: BLE001
                result = importer.ImportResult()
                result.errors.append(f"Failed to read file: {exc}")
            ud = st.session_state.setdefault("uploaded_data", {})
            errs = st.session_state.setdefault("_import_errors", {})
            if result.ok:
                ud[import_platform] = result
                errs.pop(import_platform, None)
            else:
                ud.pop(import_platform, None)
                errs[import_platform] = result.errors
            digests[import_platform] = digest
            st.rerun()

    # Import status and error messages: shown per platform, without overwriting each other
    uploaded_data = st.session_state.get("uploaded_data") or {}
    for pname, r in uploaded_data.items():
        if isinstance(r, importer.ImportResult) and r.ok:
            st.success(f"✅ Imported `{pname}`: {r.source_name} · {r.n_rows} rows")
    for pname, errs in (st.session_state.get("_import_errors") or {}).items():
        st.error(f"❌ `{pname}` import failed — fix the file and retry")
        for e in errs:
            st.error(e)
    if uploaded_data:
        with st.expander("⚠️ Import Notes", expanded=False):
            for pname, r in uploaded_data.items():
                for w in r.warnings:
                    st.caption(f"· [{pname}] " + w)
        if st.button("🗑 Clear Imported Data", use_container_width=True):
            st.session_state["import_reset"] = st.session_state.get("import_reset", 0) + 1
            st.session_state["uploaded_data"] = {}
            st.session_state["_upload_digests"] = {}
            st.session_state["_import_errors"] = {}
            for key in ("strategy_plan", "action_statuses", "_fp"):
                st.session_state.pop(key, None)
            st.rerun()

    # Footer: model status (lightweight display, no dedicated settings page)
    st.divider()
    if LLM_API_KEY:
        st.caption(f"🤖 LLM enabled: `{LLM_MODEL}`")
    else:
        st.caption("🤖 Rule-engine mode (no API key configured)")

view = df[df["platform_name"].isin(selected)] if selected else df
if view.empty:
    st.warning("Please select at least one platform.")
    st.stop()

fingerprint = tuple(sorted(selected))

# --------------------------------------------------------------------------- #
# Title (global)
# --------------------------------------------------------------------------- #
st.title("📈 AdPilot · Multi-Platform Ads AI Assistant")
st.caption("Google Ads · TikTok Ads · Meta Ads · Amazon Ads — Overview / Platform Detail / AI Diagnostics / Strategy Approvals")

# --------------------------------------------------------------------------- #
# Page 1: 📊 Overview
# --------------------------------------------------------------------------- #
if nav == NAV_OVERVIEW:
    if data_source == "imported":
        platform_list = ", ".join(uploaded_data.keys())
        st.caption(
            f"📥 Data source: imported {len(uploaded_data)} platform(s) ({platform_list}) · {len(df)} rows total"
        )
        with st.expander("📥 Import Preview & Field Mapping"):
            for pname, r in uploaded_data.items():
                st.markdown(
                    f"**Platform**: {pname} | **File**: `{r.source_name}` | **Rows**: {r.n_rows}"
                )
                if r.field_map:
                    st.markdown("Field mapping (target field ← uploaded column)")
                    st.dataframe(
                        pd.DataFrame(
                            [{"Target Field": k, "Uploaded Column": v} for k, v in r.field_map.items()]
                        ),
                        hide_index=True,
                        use_container_width=True,
                    )
                if r.unrecognized:
                    st.caption("Unused columns: " + ", ".join(r.unrecognized))
            st.markdown("**Merged data preview (first 10 rows)**")
            st.dataframe(df.head(10), hide_index=True, use_container_width=True)

    total_spend = view["spend"].sum()
    total_conv = view["conversions"].sum()
    total_clicks = view["clicks"].sum()
    total_imp = view["impressions"].sum()
    overall_cpa = total_spend / total_conv if total_conv else float("nan")
    n_plans = view["plan_id"].nunique()

    has_conv = bool(view["conversions"].notna().any())
    has_imp = bool(view["impressions"].notna().any())
    has_gmv = "gmv" in view.columns and bool(view["gmv"].notna().any())
    total_gmv = float(view["gmv"].sum()) if has_gmv else float("nan")
    total_roi = total_gmv / total_spend if (has_gmv and total_spend) else float("nan")

    k1, k2, k3, k4, k5, k6, k7 = st.columns(7)
    k1.metric("Total Spend", f"${total_spend:,.0f}")
    k2.metric("Conversions", f"{total_conv:,}" if has_conv else "—")
    k3.metric("Total GMV", f"${total_gmv:,.0f}" if pd.notna(total_gmv) else "—")
    k4.metric("Overall ROI", f"{total_roi:.2f}" if pd.notna(total_roi) else "—")
    k5.metric("Overall CPA", f"${overall_cpa:,.1f}" if (has_conv and total_conv) else "—")
    k6.metric("CTR", f"{total_clicks / total_imp:.2%}" if (has_imp and total_imp) else "—")
    k7.metric("Active Campaigns", f"{n_plans}")

    st.subheader("📊 Cross-Platform KPIs")
    pf = platform_summary(view).sort_values("spend", ascending=False)

    left, right = st.columns(2)
    with left:
        st.markdown("**Total Spend by Platform**")
        fig = go.Figure(go.Bar(
            x=pf["platform_name"],
            y=pf["spend"],
            marker_color=[PALETTE.get(n, "#888888") for n in pf["platform_name"]],
            text=[f"${v:,.0f}" for v in pf["spend"]],
            textposition="outside",
            hovertemplate="%{x}<br>Spend $%{y:,.0f}<extra></extra>",
        ))
        st.plotly_chart(_chart_layout(fig), use_container_width=True)

    with right:
        st.markdown("**Overall CPA by Platform**")
        fig = go.Figure(go.Bar(
            x=pf["platform_name"],
            y=pf["cpa"],
            marker_color=[PALETTE.get(n, "#888888") for n in pf["platform_name"]],
            text=[f"${v:,.1f}" if pd.notna(v) else "—" for v in pf["cpa"]],
            textposition="outside",
            hovertemplate="%{x}<br>CPA $%{y:,.1f}<extra></extra>",
        ))
        st.plotly_chart(_chart_layout(fig), use_container_width=True)

    st.markdown("**Full-Cycle CPA Trend**")
    daily = view.groupby(["date", "platform_name"], as_index=False).agg(
        spend=("spend", "sum"), conversions=("conversions", "sum")
    )
    daily["cpa"] = np.where(daily["conversions"] > 0, daily["spend"] / daily["conversions"], np.nan)

    fig = go.Figure()
    for name in [n for n in PLATFORM_ORDER if n in selected]:
        d = daily[daily["platform_name"] == name].sort_values("date")
        if d.empty:
            continue
        color = PALETTE[name]
        fig.add_trace(go.Scatter(
            x=d["date"], y=d["cpa"], name=name, mode="lines+markers",
            line=dict(color=color, width=2),
            marker=dict(size=6, color=color),
            hovertemplate=f"{name}<br>%{{x|%m-%d}} CPA $%{{y:,.1f}}<extra></extra>",
        ))
        last = d.iloc[-1]
        if pd.notna(last["cpa"]):
            fig.add_annotation(
                x=last["date"], y=last["cpa"], text=f"${last['cpa']:.0f}",
                showarrow=False, xanchor="left", xshift=6, font=dict(color=color, size=12),
            )
    st.plotly_chart(_chart_layout(fig, showlegend=True), use_container_width=True)

    if st.button("🔄 Regenerate Mock Data", use_container_width=True):
        write_csv(generate_data(seed=random.randint(1, 1_000_000)))
        get_df.clear()
        for key in ("strategy_plan", "action_statuses", "_fp"):
            st.session_state.pop(key, None)
        st.rerun()

# --------------------------------------------------------------------------- #
# Page 2: 📈 Platform Detail
# --------------------------------------------------------------------------- #
elif nav == NAV_PLATFORM:
    st.subheader("📈 Platform Detail")
    platform_names = sorted(view["platform_name"].unique().tolist())
    plat = st.selectbox("Select ad channel", platform_names, key="detail_platform")
    pview = view[view["platform_name"] == plat]
    if pview.empty:
        st.info("No data available for this platform yet.")
    else:
        ps = platform_summary(pview).iloc[0]
        has_gmv = "gmv" in pview.columns and bool(pview["gmv"].notna().any())
        gmv = float(pview["gmv"].sum()) if has_gmv else float("nan")
        roi = gmv / float(ps["spend"]) if (has_gmv and ps["spend"]) else float("nan")

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Total Spend", f"${ps['spend']:,.0f}")
        m2.metric("Conversions", f"{int(ps['conversions']):,}")
        m3.metric("CPA", f"${ps['cpa']:,.1f}" if pd.notna(ps['cpa']) else "—")
        m4.metric("CTR", f"{ps['ctr']:.2%}" if pd.notna(ps['ctr']) else "—")
        m5.metric("GMV", f"${gmv:,.0f}" if pd.notna(gmv) else "—")
        m6.metric("ROI", f"{roi:.2f}" if pd.notna(roi) else "—")

        st.markdown(f"**{plat} · Spend & CPA Trend**")
        daily = pview.groupby("date", as_index=False).agg(
            spend=("spend", "sum"), conversions=("conversions", "sum")
        )
        daily["cpa"] = np.where(daily["conversions"] > 0, daily["spend"] / daily["conversions"], np.nan)

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=daily["date"], y=daily["spend"], name="Spend",
            marker_color=PALETTE.get(plat, "#888888"),
            hovertemplate="%{x|%m-%d}<br>Spend $%{y:,.0f}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=daily["date"], y=daily["cpa"], name="CPA", mode="lines+markers",
            line=dict(color="#E69F00", width=2.5),
            marker=dict(size=6, color="#E69F00"), yaxis="y2",
            hovertemplate="%{x|%m-%d}<br>CPA $%{y:,.1f}<extra></extra>",
        ))
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False, title="CPA"))
        st.plotly_chart(_chart_layout(fig, showlegend=True), use_container_width=True)

        with st.expander(f"📋 {plat} · Campaign Detail", expanded=True):
            st.dataframe(
                plan_summary(pview).rename(columns=COL_EN),
                use_container_width=True, hide_index=True,
            )

        daily_cols = ["date", "plan_name", "spend", "impressions", "clicks", "conversions", "cpa"]
        if "gmv" in pview.columns:
            daily_cols += ["gmv", "roi"]
        daily_en = {c: COL_EN.get(c, c) for c in daily_cols}
        with st.expander(f"🗓️ {plat} · Daily Detail"):
            st.dataframe(
                pview[daily_cols].sort_values("date").rename(columns=daily_en),
                use_container_width=True, hide_index=True,
            )

# --------------------------------------------------------------------------- #
# Page 3: 🤖 AI Diagnostics
# --------------------------------------------------------------------------- #
elif nav == NAV_AI:
    st.subheader("🩺 Smart Diagnostics")
    anomalies = detect_anomalies(view)
    if not anomalies:
        st.success("No anomalies detected — all campaigns are healthy.")
    for a in anomalies:
        level = a["level"]
        icon = {"critical": "🚨", "warning": "⚠️", "info": "ℹ️"}[level]
        body = f"{icon} **{a['title']}**  \n{a['detail']}  \n*Platform: {a['platform_name']}*"
        if level == "critical":
            st.error(body)
        elif level == "warning":
            st.warning(body)
        else:
            st.info(body)

    plan = _ensure_strategy(view, fingerprint)
    st.subheader("🌅 Daily Executive Brief")
    st.info(plan.summary)
    st.caption("💡 Structured strategy recommendations (budget changes / optimizations) are available on the 💡 Strategy Approvals page.")

# --------------------------------------------------------------------------- #
# Page 4: 💡 Strategy Approvals
# --------------------------------------------------------------------------- #
elif nav == NAV_STRATEGY:
    plan = _ensure_strategy(view, fingerprint)

    st.subheader("✅ Strategy Approval Board")
    if st.session_state.get("flash"):
        st.success(st.session_state.flash)
        st.session_state.flash = ""

    if "action_statuses" not in st.session_state:
        st.session_state.action_statuses = {}
    statuses = st.session_state.action_statuses

    if not plan.actions:
        st.info("No strategy recommendations yet.")
    else:
        st.dataframe(_actions_frame(plan.actions, statuses), use_container_width=True, hide_index=True)

        st.markdown("**Approve item by item**")
        for i, a in enumerate(plan.actions):
            sts = statuses.get(i, "pending")
            with st.container(border=True):
                c1, c2, c3, c4, c5 = st.columns([2.2, 1.2, 1.0, 3.4, 1.4])
                c1.markdown(
                    f"**{a.plan_name}**  \n<small>{PLATFORM_NAMES.get(a.platform, a.platform)} · `{a.plan_id}`</small>",
                    unsafe_allow_html=True,
                )
                c2.markdown(ACTION_TYPE_NAMES.get(a.action_type.value, a.action_type.value))
                c3.markdown(_format_ratio(a))
                c4.caption(a.adjustment_reason)
                if sts == "approved":
                    c5.success("Approved ✅")
                elif sts == "rejected":
                    c5.error("Rejected ❌")
                else:
                    b1, b2 = c5.columns(2)
                    if b1.button("Approve", key=f"appr_{plan.plan_id}_{i}"):
                        statuses[i] = "approved"
                        st.rerun()
                    if b2.button("Reject", key=f"rej_{plan.plan_id}_{i}"):
                        statuses[i] = "rejected"
                        st.rerun()

        col_a, col_b, col_c = st.columns(3)
        if col_a.button("✅ Approve All", use_container_width=True):
            for i in range(len(plan.actions)):
                statuses[i] = "approved"
            st.rerun()
        if col_b.button("❌ Reject All", use_container_width=True):
            for i in range(len(plan.actions)):
                statuses[i] = "rejected"
            st.rerun()
        if col_c.button("💾 Write Back Approvals", use_container_width=True):
            path = write_approvals(plan, statuses)
            if path is None:
                st.warning("No approvals to write back — approve/reject first.")
            else:
                n = sum(1 for v in statuses.values() if v != "pending")
                st.session_state.flash = f"✅ Wrote {n} approval record(s) to `{path.name}`"
                st.session_state.action_statuses = {}
                st.rerun()

    if st.button("🧠 Regenerate Strategy", use_container_width=True):
        st.session_state.pop("strategy_plan", None)
        st.session_state.pop("action_statuses", None)
        st.rerun()

    with st.expander("🗂️ Approval History"):
        approvals = load_approvals()
        if approvals.empty:
            st.caption("No records yet.")
        else:
            st.dataframe(approvals, use_container_width=True, hide_index=True)
