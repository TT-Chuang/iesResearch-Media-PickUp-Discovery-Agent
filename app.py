import csv
import json
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlsplit

import anthropic
import pandas as pd
import requests
import streamlit as st
from serpapi import GoogleSearch

TAIPEI = timezone(timedelta(hours=8))
PAGES_PER_QUERY = 1  # Fixed to 1 page per query (10 results = 1 SerpApi credit)
CLASSIFY_BATCH_SIZE = 15  # Prevent JSON truncation during classification
IES_DAILY_LIMIT = 5
USAGE_DB = "usage_limit.db"

# 2026 Claude API Pricing (USD per 1M tokens)
MODEL_PRICING = {
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50},
    "claude-sonnet-5-6": {"input": 2.00, "output": 10.00},
}

EXCLUDED_DOMAINS = (
    "facebook.com", "fb.com", "instagram.com", "threads.net", "threads.com",
    "x.com", "twitter.com", "t.co", "linkedin.com", "tiktok.com",
    "youtube.com", "youtu.be", "reddit.com", "pinterest.com",
    "eurekalert.org", "newswise.com", "prnewswire.com",
    "businesswire.com", "globenewswire.com",
)

GOOGLE_HOST = re.compile(r"(?:www\.)?google\.(?:com|[a-z]{2}|(?:com|co)\.[a-z]{2})")
RELATIVE_DATE = re.compile(r"(\d+)\s+(minute|hour|day|week)s?\s+ago", re.IGNORECASE)
OTHER_RELATIVE_DATE = re.compile(r"\bago\b", re.IGNORECASE)
RELATIVE_UNITS = {"minute": "minutes", "hour": "hours", "day": "days", "week": "weeks"}


# --- Quota Tracking (SQLite) ---
def _init_usage_db():
    conn = sqlite3.connect(USAGE_DB)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS daily_usage (
            user_role TEXT,
            date TEXT,
            count INTEGER,
            PRIMARY KEY (user_role, date)
        )"""
    )
    conn.commit()
    return conn


def get_usage_today(user_role: str) -> int:
    today = datetime.now(TAIPEI).strftime("%Y-%m-%d")
    conn = _init_usage_db()
    cur = conn.execute(
        "SELECT count FROM daily_usage WHERE user_role = ? AND date = ?",
        (user_role, today),
    )
    row = cur.fetchone()
    conn.close()
    return row[0] if row else 0


def increment_usage(user_role: str) -> int:
    today = datetime.now(TAIPEI).strftime("%Y-%m-%d")
    conn = _init_usage_db()
    cur = conn.execute(
        "SELECT count FROM daily_usage WHERE user_role = ? AND date = ?",
        (user_role, today),
    )
    row = cur.fetchone()
    new_count = (row[0] + 1) if row else 1
    conn.execute(
        "INSERT OR REPLACE INTO daily_usage (user_role, date, count) VALUES (?, ?, ?)",
        (user_role, today, new_count),
    )
    conn.commit()
    conn.close()
    return new_count


# --- HTML Text Extraction ---
class TextExtractor(HTMLParser):
    """Lightweight HTML-to-text extractor for reading PR URL content."""
    def __init__(self):
        super().__init__()
        self.skip = False
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "svg", "nav", "footer"):
            self.skip = True

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "svg", "nav", "footer"):
            self.skip = False

    def handle_data(self, text):
        if not self.skip:
            cleaned = " ".join(text.split())
            if cleaned:
                self.parts.append(cleaned)

    def get_text(self) -> str:
        return " ".join(self.parts)


def fetch_pr_text(url: str, max_chars: int = 8000) -> str:
    """Fetch plain text from the original press release URL."""
    if not url or not url.startswith(("http://", "https://")):
        return ""
    try:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; iesResearchBot/1.0)"}
        resp = requests.get(url, headers=headers, timeout=(5, 10))
        resp.raise_for_status()
        if "html" not in resp.headers.get("Content-Type", "").lower():
            return ""
        parser = TextExtractor()
        parser.feed(resp.text)
        return parser.get_text()[:max_chars]
    except Exception:
        return ""


# --- Cost Estimation & Tracking ---
def estimate_step1_cost(num_releases: int, model_id: str):
    """Estimate cost for Step 1 (Fingerprint Extraction + Query Expansion, incl. Thinking tokens)."""
    est_in = num_releases * 2200
    est_out = num_releases * 1200
    rates = MODEL_PRICING.get(model_id, {"input": 2.0, "output": 10.0})
    usd = (est_in / 1_000_000) * rates["input"] + (est_out / 1_000_000) * rates["output"]
    return est_in, est_out, usd


def estimate_step2_cost(total_selected_queries: int, num_active_prs: int, model_id: str):
    """Estimate cost for Step 2 (SerpApi fixed 1 page/query + batched Claude classification)."""
    total_serp_calls = total_selected_queries * PAGES_PER_QUERY
    est_candidates = total_serp_calls * 6
    est_batches = max(num_active_prs, (est_candidates + CLASSIFY_BATCH_SIZE - 1) // CLASSIFY_BATCH_SIZE)
    est_in = est_batches * 500 + est_candidates * 140
    est_out = est_batches * 600 + est_candidates * 50
    rates = MODEL_PRICING.get(model_id, {"input": 2.0, "output": 10.0})
    usd = (est_in / 1_000_000) * rates["input"] + (est_out / 1_000_000) * rates["output"]
    return total_serp_calls, est_in, est_out, usd


def track_actual_cost(model_id: str, usage):
    """Accumulate actual token usage and USD cost."""
    rates = MODEL_PRICING.get(model_id, {"input": 2.0, "output": 10.0})
    in_cost = (usage.input_tokens / 1_000_000) * rates["input"]
    out_cost = (usage.output_tokens / 1_000_000) * rates["output"]
    st.session_state["actual_cost"] = st.session_state.get("actual_cost", 0.0) + in_cost + out_cost
    st.session_state["actual_in"] = st.session_state.get("actual_in", 0) + usage.input_tokens
    st.session_state["actual_out"] = st.session_state.get("actual_out", 0) + usage.output_tokens


def extract_json(text: str):
    """Safely extract JSON array or object from LLM response."""
    match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return None


def get_response_text(msg) -> str:
    """Safely extract text content, skipping any ThinkingBlock."""
    return "\n".join(
        block.text for block in msg.content if getattr(block, "type", None) == "text"
    )


# --- LLM Step 1: Fingerprint & Query Expansion ---
def extract_fingerprint_and_queries(client, model_id: str, title: str, pr_url: str, max_q: int = 10):
    pr_text = fetch_pr_text(pr_url)
    source_block = pr_text if pr_text else "(PR webpage could not be fetched; rely on title and URL only.)"

    prompt = f"""You are a senior media pickup strategist for iesResearch.
Analyze this press release and do two things in a single JSON response:

1. Extract a "fingerprint" object with:
   - doi: paper DOI if found (or "")
   - journal: journal name if found (or "")
   - institution: research institution/university name if found (or "")
   - lead_author: corresponding/lead author name if found (or "")
   - key_terms: list of 3-6 highly distinctive technical terms, proper nouns, or unique numbers/dates

2. Generate up to {max_q} high-recall Google search "queries" derived directly from the fingerprint, covering:
   - Direct pickup: exact/shortened title, exact DOI (if found), or PR URL snippet
   - Author & institution: author + unique term
   - Unique findings/numbers: distinctive terms + numbers (catches rewritten headlines)
   - Multilingual translations: 2-3 queries in major non-English languages relevant to the topic/region
   - Secondary syndication: 1 query combining a common science aggregator (e.g., ScienceDaily or SciTechDaily) with a distinctive keyword

Press Release Title: {title}
PR URL: {pr_url or "N/A"}
PR Content Excerpt:
{source_block}

Return ONLY a valid JSON object with exactly two top-level keys:
{{
  "fingerprint": {{
    "doi": "",
    "journal": "",
    "institution": "",
    "lead_author": "",
    "key_terms": []
  }},
  "queries": []
}}"""

    msg = client.messages.create(
        model=model_id,
        max_tokens=4000,
        messages=[{"role": "user", "content": prompt}],
    )
    track_actual_cost(model_id, msg.usage)
    raw_text = get_response_text(msg)
    data = extract_json(raw_text)
    if isinstance(data, dict):
        fp = data.get("fingerprint") or {}
        qs = data.get("queries") or [title]
        qs = [str(q).strip() for q in qs[:max_q] if str(q).strip()]
        return fp, qs, bool(pr_text)

    st.error(f"JSON parsing failed for '{title}'. Raw model output:\n\n{raw_text[:1000]}")
    return {}, [title], bool(pr_text)


# --- LLM Step 3: Batched Relevance & Pickup Classification ---
def classify_batch(client, model_id: str, title: str, fingerprint: dict, batch: list):
    compact = [
        {
            "id": i,
            "source": c["Media Outlet"],
            "title": c["Result Title"],
            "snippet": c["Snippet"],
            "url": c["URL"],
        }
        for i, c in enumerate(batch)
    ]

    prompt = f"""You are a PR media analyst for iesResearch. Evaluate which search results actually cover or cite this press release using its fingerprint.

Original Title: {title}
Research Fingerprint: {json.dumps(fingerprint, ensure_ascii=False)}

Exclusion rule (VERY IMPORTANT):
- Set `is_relevant` to `false` if the result is from an academic repository, institutional archive, preprint server, citation index, publisher paper page, or database entry that ONLY matches metadata (e.g., only matching the DOI, paper title, and/or author name without actual news, blog, or editorial coverage).

For relevant items (`is_relevant: true`), classify:
- language: e.g., English, German, Turkish, Chinese, etc.
- pickup_type:
  - "Institutional" (the research institution's own website/newsroom)
  - "Type 1" (news aggregator, bulletin, brief listing)
  - "Type 2" (direct repost, syndicated press release, straight translation)
  - "Type 3" (edited reporting, new angle, or original interview)
- evidence: one short sentence citing the matched DOI, author, institution, or distinctive finding (avoid unescaped double quotes)

Items:
{json.dumps(compact, ensure_ascii=False)}

Return ONLY a JSON array of objects with keys: id, is_relevant, language, pickup_type, evidence."""

    msg = client.messages.create(
        model=model_id,
        max_tokens=4000,
        messages=[{"role": "user", "content": prompt}],
    )
    track_actual_cost(model_id, msg.usage)
    raw_text = get_response_text(msg)
    parsed = extract_json(raw_text)
    if not isinstance(parsed, list):
        st.warning(f"Classification JSON parsing failed for a batch of '{title}'. Keeping unclassified items.")
        return batch

    by_id = {int(item["id"]): item for item in parsed if isinstance(item, dict) and "id" in item}
    verified = []
    for i, c in enumerate(batch):
        info = by_id.get(i)
        if not info or not info.get("is_relevant", False):
            continue
        c["Language"] = info.get("language", "")
        c["Pickup Type"] = info.get("pickup_type", "")
        c["Evidence"] = info.get("evidence", "")
        verified.append(c)
    return verified


def classify_results(client, model_id: str, title: str, fingerprint: dict, candidates: list):
    if not candidates:
        return []
    verified_all = []
    for start in range(0, len(candidates), CLASSIFY_BATCH_SIZE):
        batch = candidates[start:start + CLASSIFY_BATCH_SIZE]
        verified_all.extend(classify_batch(client, model_id, title, fingerprint, batch))
    return verified_all


def build_pr_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize total pickups, top outlet(s), and earliest/latest pickup dates per press release."""
    summary_rows = []
    for pr_title, group in df.groupby("Original Title", sort=False):
        total = len(group)

        outlets = group["Media Outlet"].fillna("").astype(str).str.strip()
        outlets = outlets[outlets != ""]
        if not outlets.empty:
            counts = outlets.value_counts()
            max_count = counts.max()
            top_list = counts[counts == max_count].index.tolist()
            top_outlet = f"{', '.join(top_list)} ({max_count})"
        else:
            top_outlet = "N/A"

        parsed_dates = pd.to_datetime(group["Result Published Date"], errors="coerce").dropna()
        if not parsed_dates.empty:
            earliest = parsed_dates.min().strftime("%Y-%m-%d")
            latest = parsed_dates.max().strftime("%Y-%m-%d")
        else:
            earliest = "N/A"
            latest = "N/A"

        summary_rows.append({
            "Press Release": pr_title,
            "Total Pickups": total,
            "Top Outlet(s)": top_outlet,
            "Earliest Pickup": earliest,
            "Latest Pickup": latest,
        })

    return pd.DataFrame(summary_rows)


# --- Search & URL Utilities ---
def publisher_url(result):
    for field in ("link", "redirect_link"):
        value = (result.get(field) or "").strip()
        try:
            parsed = urlsplit(value)
            is_google = not parsed.netloc or GOOGLE_HOST.fullmatch(parsed.hostname or "")
            if is_google and parsed.path in ("/url", "/goto"):
                q = parse_qs(parsed.query)
                value = (q.get("url") or q.get("q") or [""])[0]
                parsed = urlsplit(value)
            if parsed.scheme in ("http", "https") and parsed.hostname:
                if not (GOOGLE_HOST.fullmatch(parsed.hostname) and parsed.path in ("/url", "/goto")):
                    return value
        except ValueError:
            continue
    return ""


def parse_calendar_date(value):
    parsed = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(parsed) else parsed.date()


def result_date_for_comparison(value, searched_at):
    label = value.strip()
    if not label:
        return None
    rel = RELATIVE_DATE.fullmatch(label)
    if rel:
        amount, unit = rel.groups()
        return (searched_at - timedelta(**{RELATIVE_UNITS[unit.lower()]: int(amount)})).date()
    if label.lower() == "yesterday":
        return searched_at.date() - timedelta(days=1)
    if label.lower() == "today":
        return searched_at.date()
    if OTHER_RELATIVE_DATE.search(label):
        return None
    return parse_calendar_date(label)


def search_query(query: str, title: str, release_date, api_key: str, seen: set):
    """Search page 1 only via SerpApi (10 organic results + top stories)."""
    params = {
        "engine": "google",
        "q": query,
        "hl": "en",
        "device": "desktop",
        "api_key": api_key,
    }
    response = GoogleSearch(params).get_dict()
    if response.get("error"):
        if "hasn't returned any results" in response["error"].lower():
            return []
        raise RuntimeError(response["error"])

    created_at = (response.get("search_metadata") or {}).get("created_at")
    ts = pd.to_datetime(created_at, errors="coerce", utc=True)
    searched_at = datetime.now(TAIPEI) if pd.isna(ts) else ts.astimezone(TAIPEI)

    results = list(response.get("organic_results", [])) + list(response.get("top_stories", []))
    rows = []
    for r in results:
        url = publisher_url(r).split("#", 1)[0]
        host = urlsplit(url).hostname or ""
        if not host or url in seen:
            continue
        if any(host == d or host.endswith("." + d) for d in EXCLUDED_DOMAINS):
            continue
        seen.add(url)

        displayed_date = r.get("date") or ""
        result_date = result_date_for_comparison(displayed_date, searched_at)
        if release_date and result_date and result_date < release_date:
            continue

        rows.append({
            "Original Title": title,
            "Original Published Date": release_date.isoformat() if release_date else "",
            "Media Outlet": r.get("source") or host,
            "Result Title": r.get("title") or "",
            "Snippet": r.get("snippet") or "",
            "Result Published Date": result_date.isoformat() if result_date else displayed_date,
            "Language": "",
            "Pickup Type": "",
            "URL": url,
            "Evidence": "",
        })
    return rows


# --- Main App ---
def main():
    app_name = "iesResearch Media PickUp Discovery Agent"
    st.set_page_config(page_title=app_name, layout="wide")
    st.title(app_name)
    st.markdown(
        "- **Recommended:** Upload 3–5 press releases per run.\n"
        "- **CSV format:** To avoid unnecessary noise, include only 3 columns: `Title`, `Published Date`, `PR URL`."
    )

    # --- Sidebar Role & API Key Configuration ---
    user_role = st.sidebar.radio("User Mode", ["ies", "admin"], horizontal=True)

    # SerpApi key: always entered by the user
    serpapi_key = st.sidebar.text_input("SerpApi key", type="password").strip()

    if user_role == "ies":
        used_today = get_usage_today("ies")
        remaining = max(0, IES_DAILY_LIMIT - used_today)
        claude_key = (
            st.secrets.get("ANTHROPIC_API_KEY", "").strip()
            if "ANTHROPIC_API_KEY" in st.secrets
            else ""
        )
        st.sidebar.metric("ies Remaining Runs Today", f"{remaining} / {IES_DAILY_LIMIT}")
        st.sidebar.caption("Resets daily at 00:00 (Taipei time). Shared across all ies users.")
        if not claude_key:
            st.sidebar.error("ANTHROPIC_API_KEY not found in .streamlit/secrets.toml.")
    else:
        remaining = None
        claude_key = st.sidebar.text_input("Claude API key (admin)", type="password").strip()
        st.sidebar.caption("Admin mode: Unlimited runs using your own Claude API key.")

    model_id = st.sidebar.selectbox(
        "Claude model",
        options=list(MODEL_PRICING.keys()),
        index=0,
        help="Haiku 5.5 offers the lowest cost and is recommended for batch filtering and classification.",
    )
    num_queries = st.sidebar.slider(
        "Expanded queries to generate per PR",
        min_value=4,
        max_value=15,
        value=10,
        help="Each query searches page 1 only (1 SerpApi credit per query). Recommended: 8–10 for initial tracking, 5–6 for weekly follow-ups.",
    )

    cost_box = st.sidebar.container()

    # --- Role & Daily Quota Gate (Placed BEFORE Step 1) ---
    is_ies_blocked = (user_role == "ies" and remaining is not None and remaining <= 0)
    if user_role == "ies":
        if is_ies_blocked:
            st.error(
                f"Daily quota reached for **ies** ({IES_DAILY_LIMIT} / {IES_DAILY_LIMIT} runs used today). "
                "Resets at 00:00 (Taipei time). Switch to **admin** mode in the sidebar to use your own Claude API key."
            )
            st.stop()
        else:
            st.info(
                f"**ies Mode:** **{remaining} / {IES_DAILY_LIMIT}** runs remaining today "
                "(shared across all ies users, resets at 00:00 Taipei time)."
            )

    # --- CSV Upload ---
    uploaded_file = st.file_uploader(
        "Upload a CSV file for fingerprint extraction.",
        type=["csv"],
    )
    if uploaded_file is None:
        for k in ("fingerprints", "expanded_queries", "pickup_report", "last_file_bytes"):
            st.session_state.pop(k, None)
        return

    file_bytes = uploaded_file.getvalue()
    if st.session_state.get("last_file_bytes") != file_bytes:
        st.session_state["last_file_bytes"] = file_bytes
        for k in ("fingerprints", "expanded_queries", "pickup_report"):
            st.session_state.pop(k, None)
        st.session_state["actual_cost"] = 0.0
        st.session_state["actual_in"] = 0
        st.session_state["actual_out"] = 0

    try:
        csv_text = file_bytes.decode("utf-8-sig")
        reader = csv.DictReader(csv_text.splitlines(keepends=True))
        columns = {name.strip().lower(): name for name in reader.fieldnames or []}
        title_column = columns.get("title")
        date_column = columns.get("published date") or columns.get("date")
        pr_url_column = columns.get("pr url")
        if title_column is None or date_column is None:
            st.error("The CSV needs a Title column and a Published Date or Date column.")
            return
        releases = [
            (row[title_column].strip(), row.get(date_column), (row.get(pr_url_column) or "").strip())
            for row in reader
            if row.get(title_column) and row[title_column].strip()
        ]
    except (UnicodeError, csv.Error):
        st.error("Upload a valid UTF-8 CSV.")
        return

    if not releases:
        st.info("The CSV has no press release titles.")
        return

    # --- Step 1: Extract Fingerprint & Expand Queries ---
    st.subheader("Step 1: Extract Fingerprints & Expand Queries")
    s1_in, s1_out, s1_usd = estimate_step1_cost(len(releases), model_id)
    st.caption(
        f"{len(releases)} press release(s) detected. "
        f"Step 1 costs ~${s1_usd:.4f} USD (~{s1_in:,} in / {s1_out:,} out tokens, incl. thinking overhead)."
    )

    if st.button("Extract Fingerprints & Generate Queries", disabled=not claude_key or is_ies_blocked):
        if user_role == "ies":
            if get_usage_today("ies") >= IES_DAILY_LIMIT:
                st.error(f"Daily limit reached for 'ies' ({IES_DAILY_LIMIT} runs/day). Please try again tomorrow.")
                st.stop()
            increment_usage("ies")

        client = anthropic.Anthropic(api_key=claude_key)
        fps = {}
        expanded = {}
        progress = st.progress(0)
        for idx, (title, _, pr_url) in enumerate(releases):
            try:
                fp, qs, fetched = extract_fingerprint_and_queries(client, model_id, title, pr_url, num_queries)
                fps[title] = {"data": fp, "fetched": fetched}
                expanded[title] = qs
            except Exception as exc:
                st.warning(f"Failed for '{title}': {exc}")
                fps[title] = {"data": {}, "fetched": False}
                expanded[title] = [title]
            progress.progress((idx + 1) / len(releases))
        progress.empty()
        st.session_state["fingerprints"] = fps
        st.session_state["expanded_queries"] = expanded
        st.session_state.pop("pickup_report", None)

    expanded_map = st.session_state.get("expanded_queries")
    fp_map = st.session_state.get("fingerprints", {})
    selected_queries_by_pr = {}

    # --- Step 2: Review Fingerprints & Select Queries ---
    if expanded_map:
        st.divider()
        st.subheader("Step 2: Review Fingerprints & Select Queries")
        st.caption("Uncheck any queries you don't need. The estimated cost in the left sidebar updates automatically.")

        for idx, (title, _, _) in enumerate(releases):
            with st.expander(f"{idx + 1}. {title}", expanded=True):
                fp_entry = fp_map.get(title, {})
                fp = fp_entry.get("data", {})
                if fp:
                    st.markdown("**Extracted Fingerprint**")
                    c1, c2 = st.columns(2)
                    c1.write(f"- **DOI:** `{fp.get('doi') or 'N/A'}`")
                    c1.write(f"- **Journal:** {fp.get('journal') or 'N/A'}")
                    c2.write(f"- **Author:** {fp.get('lead_author') or 'N/A'}")
                    c2.write(f"- **Institution:** {fp.get('institution') or 'N/A'}")
                    terms = fp.get("key_terms") or []
                    if terms:
                        st.write(f"- **Distinctive Terms:** {', '.join(terms)}")
                    if not fp_entry.get("fetched"):
                        st.caption("ℹ️ PR URL was missing or blocked; fingerprint was inferred from Title/URL only.")

                st.markdown("**Derived Search Queries**")
                q_list = expanded_map.get(title, [title])
                chosen = []
                for q_idx, q in enumerate(q_list):
                    if st.checkbox(q, value=True, key=f"q_{idx}_{q_idx}"):
                        chosen.append(q)
                extra = st.text_input(
                    "Add custom query (optional, separate multiple with `;`)",
                    key=f"extra_{idx}",
                    placeholder="e.g., exact DOI or translated headline",
                )
                if extra.strip():
                    chosen.extend([item.strip() for item in extra.split(";") if item.strip()])
                selected_queries_by_pr[title] = chosen

        total_selected = sum(len(qs) for qs in selected_queries_by_pr.values())
        num_active_prs = sum(1 for qs in selected_queries_by_pr.values() if qs)
        serp_credits, est_in, est_out, est_usd = estimate_step2_cost(
            total_selected, num_active_prs, model_id
        )

        with cost_box:
            st.divider()
            st.subheader("Dynamic Cost Estimate")
            st.metric("Selected Queries", f"{total_selected}")
            st.metric("SerpApi Credits (1 page each)", f"{serp_credits}")
            st.metric(f"Est. Claude Cost ({model_id})", f"~${est_usd:.4f} USD")
            st.caption(f"~{est_in:,} in / {est_out:,} out tokens (incl. thinking overhead)")
            if st.session_state.get("actual_cost", 0.0) > 0:
                st.metric("Session Actual Spend", f"${st.session_state['actual_cost']:.4f} USD")

        if st.button(
            f"Confirm & Search ({total_selected} queries)",
            type="primary",
            disabled=not (serpapi_key and claude_key and total_selected > 0),
        ):
            client = anthropic.Anthropic(api_key=claude_key)
            all_rows = []
            warnings = []
            progress = st.progress(0)

            for idx, (title, date_text, pr_url) in enumerate(releases):
                queries = selected_queries_by_pr.get(title, [])
                if not queries:
                    progress.progress((idx + 1) / len(releases))
                    continue

                release_date = parse_calendar_date(date_text)
                if release_date is None:
                    warnings.append(f"Missing or invalid release date for '{title}'; date filter skipped.")
                seen = {pr_url.split("#", 1)[0]} if pr_url else set()
                fp = (fp_map.get(title) or {}).get("data", {})

                with st.status(f"Searching ({idx + 1}/{len(releases)}): {title[:60]}...", expanded=False):
                    candidates = []
                    for q in queries:
                        try:
                            candidates.extend(
                                search_query(q, title, release_date, serpapi_key, seen)
                            )
                        except Exception as exc:
                            warnings.append(f"Search failed for '{title}' ({q}): {exc}")

                    st.write(f"Collected {len(candidates)} unique candidate URLs. Running batched Claude classification...")
                    try:
                        verified = classify_results(client, model_id, title, fp, candidates)
                        all_rows.extend(verified)
                    except Exception as exc:
                        warnings.append(f"Classification failed for '{title}': {exc}")

                progress.progress((idx + 1) / len(releases))

            progress.empty()
            st.session_state["pickup_report"] = (file_bytes, all_rows, warnings)
    else:
        with cost_box:
            st.divider()
            st.subheader("Dynamic Cost Estimate")
            st.caption("Click **Extract Fingerprints & Generate Queries** first to review queries and calculate search cost.")

    # --- Results ---
    report = st.session_state.get("pickup_report")
    if report is None or report[0] != file_bytes:
        return

    _, rows, warnings = report
    for message in warnings:
        st.warning(message)

    actual_cost = st.session_state.get("actual_cost", 0.0)
    st.info(
        f"Run complete! Total session Claude API cost: **${actual_cost:.4f} USD** "
        f"({st.session_state.get('actual_in', 0):,} in / {st.session_state.get('actual_out', 0):,} out tokens)."
    )

    if not rows:
        st.info("No relevant media results found.")
        return

    df = pd.DataFrame(rows)
    display_cols = [
        "Original Title", "Original Published Date", "Media Outlet",
        "Result Title", "Result Published Date", "Language",
        "Pickup Type", "URL", "Evidence",
    ]
    clean_df = df[[c for c in display_cols if c in df.columns]]

    st.divider()
    st.subheader("Pickup Summary by Press Release")
    st.dataframe(build_pr_summary(clean_df), hide_index=True, use_container_width=True)

    st.subheader("Detailed Media Coverage")
    st.dataframe(clean_df, hide_index=True, use_container_width=True)
    st.download_button(
        "Download media coverage CSV",
        data=clean_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="Media_Coverage_Report.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()