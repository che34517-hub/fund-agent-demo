"""Import real ad data: read CSV / Excel, validate and normalize fields, and map to the unified AdMetric structure.

Design principles:
- Only "recognize + convert + validate"; never silently fabricate values;
- Return clear error messages when fields are missing or malformed;
- The output DataFrame has the same columns as mock_ads_7d.csv (plus gmv / roi), so the
  platform_summary / plan_summary / detect_anomalies logic in src/agent.py can be reused directly.

Compatibility highlights for real platform reports (fully generic):
- Only "date + spend" are required; everything else (conversions / impressions / clicks / GMV / ROI / campaign) is optional;
- Auto-strip aggregate header prefixes such as Total / Sum of / Average of / Grand Total etc.;
- Auto-detect misaligned headers from Excel pivot-table exports (leading empty/title rows);
- Parse dates like 2026-08-01, 2026/8/17, and month-only names like "August", while dropping "All / Total" summary rows;
- Reports with no campaign / product / scene dimension (date-only rollups) are treated as a single campaign without error.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

# Platform display name -> internal platform identifier (matches the Platform enum in src/schemas.py)
PLATFORM_CODE = {
    "TikTok Ads": "tiktok_ads",
    "Meta Ads": "meta_ads",
    "Google Ads": "google_ads",
    "Amazon Ads": "amazon_ads",
}

# Unified output column order (mock_ads_7d.csv columns plus gmv / roi)
CANONICAL_COLUMNS = [
    "date", "platform", "platform_name", "plan_id", "plan_name", "objective",
    "audience_id", "audience_tags", "spend", "impressions", "clicks",
    "conversions", "ctr", "cvr", "cpa", "gmv", "roi",
]

# Normalized target field -> common source column names (with/without unit suffixes)
COLUMN_ALIASES = {
    "date": ["date", "day", "report date", "report_date", "stat date", "stat_date", "calendar date"],
    "spend": ["spend", "cost", "charge", "spend amount", "amount spent", "total spend", "cost amount", "media cost", "ad spend"],
    "impressions": ["impressions", "impression", "ad impressions", "reach", "views", "shows", "show_cnt", "impr"],
    "clicks": ["clicks", "click", "click_cnt", "link clicks", "outbound clicks"],
    "conversions": [
        "conversions", "conversion", "convert_cnt", "converted",
        "purchases", "purchase", "orders", "order count", "checkouts",
        "results", "completed purchase", "purchase conversions",
    ],
    "gmv": [
        "gmv", "gross merchandise value", "revenue", "sales", "sales amount",
        "purchase value", "total sales", "order value", "conversion value",
    ],
    "roi": ["roi", "roas", "return on ad spend", "return on investment", "revenue on ad spend"],
    "plan_id": ["plan_id", "campaign_id", "ad_id", "adset_id", "ad_group_id", "product_id", "campaign id", "campaign"],
    "plan_name": ["plan_name", "campaign_name", "ad_name", "adset_name", "ad_group_name", "product_name", "campaign name"],
    "objective": ["objective", "campaign objective", "marketing objective", "optimization goal", "goal"],
    "audience_id": ["audience_id", "dmp_id", "audience", "custom audience id", "audience id"],
    "audience_tags": ["audience_tags", "audience tags", "interests", "interest", "targeting", "demographics"],
}

# Human-readable display names used in error messages
FIELD_LABELS = {
    "date": "Date", "spend": "Spend", "impressions": "Impressions", "clicks": "Clicks",
    "conversions": "Conversions", "gmv": "GMV", "roi": "ROI",
    "plan_id": "Campaign ID", "plan_name": "Campaign Name",
    "objective": "Objective", "audience_id": "Audience ID", "audience_tags": "Audience Tags",
}

# Aggregate header prefixes (stripped when they appear at the start), e.g. "Total Spend", "Sum of Cost".
# Note: `_norm` lowercases and removes whitespace first, so prefixes are matched without spaces.
_AGG_PREFIX_RE = re.compile(
    r"^(?:grandtotal|averageof|sumof|countof|overall|aggregate|total|average|avg|sum)[:]?"
)

# Month-only names, e.g. "August" / "Aug" -> first day of that month in the current year
_MONTH_NAMES = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}


def _norm(s: str) -> str:
    """Normalize a header: strip whitespace, lowercase, drop parenthesized units, strip aggregate prefixes."""
    s = str(s).strip().lower()
    s = re.sub(r"\([^)]*\)", "", s)          # drop "(USD)" / "(count)" unit suffixes
    s = re.sub(r"\s+", "", s)                 # drop all whitespace
    s = _AGG_PREFIX_RE.sub("", s)             # strip Total/Sum of/... prefixes
    return s


def _to_numeric(series: pd.Series) -> pd.Series:
    """Convert currency / thousands-separated / unit-suffixed numeric columns to numbers."""
    s = (
        series.astype(str)
        .str.replace(r"[$€£]", "", regex=True)
        .str.replace(r"(?i)usd", "", regex=True)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(s, errors="coerce")


def _coerce_dates(series: pd.Series) -> pd.Series:
    """Parse dates: 2026-08-01 / 2026/8/17 / month-only names like "August", else NaT."""
    def _fmt(v) -> str:
        t = str(v).strip()
        key = t.lower()
        if key in _MONTH_NAMES:
            return f"{date.today().year}-{_MONTH_NAMES[key]:02d}-01"
        return t
    return pd.to_datetime(series.map(_fmt), errors="coerce", format="mixed")


def ensure_writable(df: pd.DataFrame) -> pd.DataFrame:
    """Deep-copy and guarantee all underlying numpy arrays are writable, so read-only arrays never leak into downstream math.

    Some openpyxl / Streamlit Cloud version combinations return writeable=False arrays, which makes any
    in-place operation (e.g. ``valid &= mask``) raise "output array is read-only".
    """
    if df is None:
        return df
    df = df.copy(deep=True)
    for col in df.columns:
        arr = df[col].to_numpy()
        if not arr.flags.writeable:
            df[col] = arr.copy()
    return df


@dataclass
class ImportResult:
    """Import result: carries the normalized DataFrame on success, or error messages on failure."""
    ok: bool = False
    df: pd.DataFrame | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    field_map: dict[str, str] = field(default_factory=dict)   # target field -> source column
    recognized: list[str] = field(default_factory=list)
    unrecognized: list[str] = field(default_factory=list)
    source_name: str = ""
    platform_code: str = ""
    platform_name: str = ""
    n_rows: int = 0


def _detect_header_row(raw: pd.DataFrame) -> int:
    """Locate the real header row: the first row with >=2 non-empty string cells (skip title/empty rows)."""
    for idx in range(len(raw)):
        n_str = sum(1 for c in raw.iloc[idx] if isinstance(c, str) and c.strip())
        if n_str >= 2:
            return idx
    return 0


def read_uploaded(uploaded) -> pd.DataFrame:
    """Read an uploaded file into a DataFrame; auto-detect misaligned headers; try utf-8 / gb18030 for CSV."""
    name = str(getattr(uploaded, "name", "") or "")
    raw = uploaded.getvalue()

    if name.lower().endswith((".xlsx", ".xlsm")):
        df0 = pd.read_excel(io.BytesIO(raw), engine="openpyxl", header=None)
        hdr = _detect_header_row(df0)
        df = df0.iloc[hdr + 1:].reset_index(drop=True)
        df.columns = [str(c).strip() for c in df0.iloc[hdr].tolist()]
        return ensure_writable(df)

    for enc in ("utf-8-sig", "gb18030"):
        try:
            df0 = pd.read_csv(io.BytesIO(raw), encoding=enc, header=None)
            hdr = _detect_header_row(df0)
            df = df0.iloc[hdr + 1:].reset_index(drop=True)
            df.columns = [str(c).strip() for c in df0.iloc[hdr].tolist()]
            return ensure_writable(df)
        except UnicodeDecodeError:
            continue
    df0 = pd.read_csv(io.BytesIO(raw), encoding="utf-8", errors="replace", header=None)
    hdr = _detect_header_row(df0)
    df = df0.iloc[hdr + 1:].reset_index(drop=True)
    df.columns = [str(c).strip() for c in df0.iloc[hdr].tolist()]
    return ensure_writable(df)


def _build_lookup() -> dict[str, str]:
    lookup: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for a in aliases:
            lookup.setdefault(_norm(a), canonical)
    return lookup


def check_and_normalize(df: pd.DataFrame, platform_label: str) -> ImportResult:
    """Validate fields and convert types on a raw DataFrame, producing a reusable unified structure."""
    res = ImportResult(
        platform_code=PLATFORM_CODE.get(platform_label, ""),
        platform_name=platform_label,
    )

    if df is None or df.empty or df.shape[1] == 0:
        res.errors.append("The file is empty or has no recognizable columns.")
        return res

    # Deep-copy + force writable: unlock read-only numpy arrays that openpyxl / cloud environments may return
    # (otherwise later in-place operations would raise "output array is read-only").
    df = ensure_writable(df)

    lookup = _build_lookup()
    col_map: dict[str, str] = {}
    for col in df.columns:
        canon = lookup.get(_norm(col))
        if canon and canon not in col_map:
            col_map[canon] = str(col)
            res.recognized.append(str(col))
        elif canon is None:
            res.unrecognized.append(str(col))
    res.field_map = col_map

    # ---- Required field check: only "date + spend" are required, all others optional ----
    missing = [FIELD_LABELS[f] for f in ("date", "spend") if f not in col_map]
    if missing:
        res.errors.append("Missing required fields: " + ", ".join(missing))
        res.errors.append("Recognized fields: " + (", ".join(res.recognized) if res.recognized else "none"))
        if res.unrecognized:
            res.errors.append("Unrecognized fields (not used): " + ", ".join(res.unrecognized))
        return res

    # ---- Parse dates and core numerics, build the valid-row mask ----
    dates = _coerce_dates(df[col_map["date"]])
    valid = np.asarray(dates.notna(), dtype=bool).copy()  # explicit writable copy

    parsed: dict[str, pd.Series] = {}
    parsed["spend"] = _to_numeric(df[col_map["spend"]])
    valid = valid & np.asarray(parsed["spend"].notna(), dtype=bool)  # non-in-place, avoids read-only writes

    for f in ("conversions", "impressions", "clicks", "gmv", "roi"):
        if f in col_map:
            parsed[f] = _to_numeric(df[col_map[f]])
            valid = valid & np.asarray(parsed[f].notna(), dtype=bool)

    if int(valid.sum()) == 0:
        res.errors.append("No rows passed date/number validation — please check the file contents.")
        return res

    n_dropped = int((~valid).sum())
    if n_dropped > 0:
        res.warnings.append(
            f"{n_dropped} row(s) were dropped due to unparseable dates (e.g. summary rows like 'All/Total') or bad number formats (no values were filled in)."
        )

    dfv = df[valid].reset_index(drop=True)

    # ---- Assemble the unified structure ----
    out = pd.DataFrame()
    out["date"] = np.asarray(dates.dt.normalize())[valid]
    out["spend"] = np.asarray(parsed["spend"], dtype=float)[valid]
    for f in ("conversions", "impressions", "clicks"):
        if f in parsed:
            out[f] = np.asarray(parsed[f], dtype=float)[valid].round().astype("int64")
        else:
            out[f] = np.nan
    for f in ("gmv", "roi"):
        out[f] = np.asarray(parsed[f], dtype=float)[valid] if f in parsed else np.nan

    def _s(col: str) -> pd.Series:
        return dfv[col].astype(str).str.strip()

    # Campaign dimension: four cases handled separately; never error out when missing
    has_pid = "plan_id" in col_map
    has_pname = "plan_name" in col_map
    if has_pid and has_pname:
        out["plan_id"] = _s(col_map["plan_id"])
        out["plan_name"] = _s(col_map["plan_name"])
    elif has_pid:
        out["plan_id"] = _s(col_map["plan_id"])
        out["plan_name"] = out["plan_id"]
        res.warnings.append("No 'Campaign Name' column found — using Campaign ID as the display name.")
    elif has_pname:
        out["plan_id"] = _s(col_map["plan_name"])
        out["plan_name"] = _s(col_map["plan_name"])
        res.warnings.append("No 'Campaign ID' column found — using 'Campaign Name' as the campaign identifier.")
    else:
        account_plan = res.platform_name + " · Account Summary"
        out["plan_id"] = (res.platform_code or "account") + "_account"
        out["plan_name"] = account_plan
        res.warnings.append(
            f"This report is a date/time rollup with no campaign/product/scene dimension — treated as the single campaign \"{account_plan}\"."
        )

    # Optional fields: blank when missing (core metrics unaffected), and reported explicitly
    missing_optional = []
    for f in ("objective", "audience_id", "audience_tags"):
        if f in col_map:
            vals = dfv[col_map[f]]
            if f == "audience_tags":
                out[f] = vals.apply(
                    lambda x: "|".join(map(str, x)) if isinstance(x, (list, tuple)) else str(x)
                )
            else:
                out[f] = vals.astype(str).str.strip()
        else:
            out[f] = ""
            missing_optional.append(FIELD_LABELS[f])

    # Missing core metric hints (import still succeeds; just note which metrics are unavailable)
    missing_metrics = []
    if "conversions" not in parsed:
        missing_metrics.append("Conversions")
    if "impressions" not in parsed or "clicks" not in parsed:
        missing_metrics.append("Impressions/Clicks (CTR/CVR)")
    if "gmv" not in parsed:
        missing_metrics.append("GMV")
    if "roi" not in parsed:
        missing_metrics.append("ROI")
    if missing_metrics:
        res.warnings.append("These metric fields were not found (left blank; related metrics unavailable): " + ", ".join(missing_metrics))
    if missing_optional:
        res.warnings.append("These optional fields were not found (left blank; core metrics unaffected): " + ", ".join(missing_optional))

    # Platform fields: set uniformly from the platform selected in the sidebar
    out["platform"] = res.platform_code
    out["platform_name"] = res.platform_name

    # Derived metrics: computed from the real core metrics (NaN on zero/missing denominator, never fabricated)
    out["ctr"] = out["clicks"] / out["impressions"].replace(0, np.nan)
    out["cvr"] = out["conversions"] / out["clicks"].replace(0, np.nan)
    out["cpa"] = out["spend"] / out["conversions"].replace(0, np.nan)

    out = out[CANONICAL_COLUMNS]
    res.df = ensure_writable(out)
    res.ok = True
    res.n_rows = len(out)
    return res
