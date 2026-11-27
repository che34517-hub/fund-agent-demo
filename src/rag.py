"""Read platform best-practice rules from knowledge_base/ and perform lightweight keyword-weighted retrieval."""
from __future__ import annotations

from pathlib import Path

KB_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"

# Domain dictionary: map business context to the relevant platform rule documents
DOMAIN_TERMS = {
    "Google Ads": ["google", "search", "keyword", "shopping", "low efficiency", "wasted spend", "bid"],
    "TikTok Ads": ["tiktok", "audience overlap", "overlap", "cannibaliz", "livestream", "in-feed", "creator"],
    "Meta Ads": ["meta", "facebook", "instagram", "interest", "prospecting", "retargeting", "feed"],
}

# Generic diagnostic signal words, used for cross-document matching
GENERIC_TERMS = [
    "overlap", "cannibaliz", "cpa", "low efficiency", "bid", "audience", "conversion",
    "budget", "pause", "no conversion", "drop", "spend", "anomaly", "elevated",
]


def list_documents() -> list[Path]:
    return sorted(KB_DIR.glob("*.md"))


def load_documents() -> list[dict]:
    """Load every markdown document under knowledge_base."""
    docs = []
    for p in list_documents():
        docs.append({
            "name": p.stem,
            "path": str(p),
            "content": p.read_text(encoding="utf-8"),
        })
    return docs


def _extract_terms(query: str) -> set[str]:
    """Extract keywords from the query that hit the domain dictionary (case-insensitive)."""
    terms: set[str] = set()
    q = (query or "").lower()
    for kw_group in DOMAIN_TERMS.values():
        for kw in kw_group:
            if kw in q:
                terms.add(kw)
    for kw in GENERIC_TERMS:
        if kw in q:
            terms.add(kw)
    return terms


def _score(doc: dict, terms: set[str]) -> float:
    """Keyword-weighted scoring: title hits carry more weight (case-insensitive)."""
    name = doc["name"].lower()
    content = doc["content"].lower()
    score = 0.0
    for t in terms:
        if t in name:
            score += 3.0
        score += content.count(t) * 1.0
    return score


def retrieve(query: str, top_k: int = 2) -> list[dict]:
    """Retrieve the most relevant rule documents for a query (top_k documents)."""
    docs = load_documents()
    terms = _extract_terms(query)
    if not terms:
        return docs[:top_k]
    scored = sorted(((_score(d, terms), d) for d in docs), key=lambda x: x[0], reverse=True)
    top = [d for s, d in scored if s > 0][:top_k]
    return top or docs[:1]


def format_context(docs: list[dict]) -> str:
    """Join retrieved rules into a prompt fragment."""
    if not docs:
        return "(No relevant rules retrieved)"
    return "\n\n".join(f"### {d['name']}\n{d['content']}" for d in docs)
