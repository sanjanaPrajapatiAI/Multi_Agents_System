"""
app.py — Streamlit Web App for Multi-Agent Research Pipeline
=============================================================
Run with:  streamlit run app.py

Install extra dep:  pip install streamlit
"""

import streamlit as st
import os
import time
import requests
from bs4 import BeautifulSoup
from groq import Groq
from tavily import TavilyClient
from dotenv import load_dotenv

# ─── Page config (must be FIRST Streamlit call) ───────────────────────────────
st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
}

/* ── Background ── */
.stApp {
    background: #0a0a0f;
    color: #e8e8f0;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #0f0f1a !important;
    border-right: 1px solid #1e1e3a;
}
[data-testid="stSidebar"] * {
    color: #c8c8e0 !important;
}

/* ── Title area ── */
.hero-title {
    font-size: 3rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    background: linear-gradient(135deg, #a78bfa 0%, #60a5fa 50%, #34d399 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1;
    margin-bottom: 0.2rem;
}
.hero-sub {
    color: #6b6b9a;
    font-size: 1rem;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 0.05em;
    margin-bottom: 2rem;
}

/* ── Step cards ── */
.step-card {
    background: #13131f;
    border: 1px solid #1e1e3a;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    position: relative;
    overflow: hidden;
}
.step-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 3px; height: 100%;
    background: linear-gradient(180deg, #a78bfa, #60a5fa);
    border-radius: 3px 0 0 3px;
}
.step-card.done::before {
    background: linear-gradient(180deg, #34d399, #10b981);
}
.step-card.error::before {
    background: linear-gradient(180deg, #f87171, #ef4444);
}
.step-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.15em;
    color: #6b6b9a;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
}
.step-title {
    font-size: 1rem;
    font-weight: 600;
    color: #e8e8f0;
}

/* ── Report box ── */
.report-box {
    background: #13131f;
    border: 1px solid #1e1e3a;
    border-radius: 12px;
    padding: 2rem;
    line-height: 1.8;
    color: #d0d0e8;
    font-size: 0.95rem;
}

/* ── Score badge ── */
.score-badge {
    display: inline-block;
    background: linear-gradient(135deg, #a78bfa22, #60a5fa22);
    border: 1px solid #a78bfa55;
    border-radius: 8px;
    padding: 0.5rem 1.2rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.4rem;
    font-weight: 700;
    color: #a78bfa;
    letter-spacing: 0.05em;
}

/* ── Input ── */
.stTextInput > div > div > input {
    background: #13131f !important;
    border: 1px solid #1e1e3a !important;
    border-radius: 10px !important;
    color: #e8e8f0 !important;
    font-family: 'Syne', sans-serif !important;
    font-size: 1rem !important;
    padding: 0.75rem 1rem !important;
}
.stTextInput > div > div > input:focus {
    border-color: #a78bfa !important;
    box-shadow: 0 0 0 2px #a78bfa22 !important;
}

/* ── Button ── */
.stButton > button {
    background: linear-gradient(135deg, #a78bfa, #60a5fa) !important;
    color: #0a0a0f !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    padding: 0.65rem 2rem !important;
    width: 100% !important;
    letter-spacing: 0.02em;
    transition: opacity 0.2s;
}
.stButton > button:hover {
    opacity: 0.88 !important;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    background: #13131f !important;
    border: 1px solid #1e1e3a !important;
    border-radius: 10px !important;
}

/* ── Divider ── */
hr { border-color: #1e1e3a !important; }

/* ── Metric ── */
[data-testid="stMetric"] {
    background: #13131f;
    border: 1px solid #1e1e3a;
    border-radius: 10px;
    padding: 1rem;
}
[data-testid="stMetricValue"] {
    color: #a78bfa !important;
    font-family: 'JetBrains Mono', monospace !important;
}
</style>
""", unsafe_allow_html=True)

# ─── Load env ─────────────────────────────────────────────────────────────────
load_dotenv()

# ─── Pipeline functions (self-contained, no import needed) ────────────────────

GROQ_MODEL = "llama-3.3-70b-versatile"   # Current active model


def get_clients():
    """Initialize API clients from env or sidebar keys."""
    groq_key   = st.session_state.get("groq_key")   or os.getenv("GROQ_API_KEY", "")
    tavily_key = st.session_state.get("tavily_key") or os.getenv("TAVILY_API_KEY", "")
    if not groq_key or not tavily_key:
        return None, None
    return Groq(api_key=groq_key), TavilyClient(api_key=tavily_key)


def call_groq(client: Groq, system: str, user: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                temperature=0.4,
                max_tokens=2048,
            )
            return resp.choices[0].message.content
        except Exception as e:
            if "429" in str(e) and attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise RuntimeError(str(e)) from e


def search_web(tavily: TavilyClient, topic: str):
    results = tavily.search(query=topic, max_results=4)
    urls, chunks = [], []
    for r in results.get("results", []):
        url = r.get("url", "")
        if url:
            urls.append(url)
        chunks.append(f"### {r.get('title','')}\nURL: {url}\n{r.get('content','')[:500]}")
    return "\n\n---\n\n".join(chunks), urls


def scrape_url(url: str) -> str:
    if not url.startswith("http"):
        return ""
    try:
        headers  = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, timeout=8, headers=headers)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)[:2000]
    except Exception:
        return ""


def generate_report(client: Groq, topic: str, research: str) -> str:
    system = "You are an expert research analyst. Write clear, accurate, well-structured reports."
    user   = f"""Write a detailed research report on the topic below.

Topic: {topic}

Research Data:
{research}

Format your report exactly as:

## Introduction
[2-3 sentences]

## Key Findings
### Finding 1: [Title]
[Explanation]

### Finding 2: [Title]
[Explanation]

### Finding 3: [Title]
[Explanation]

## Conclusion
[2-3 sentences]

## Sources
[List all URLs]
"""
    return call_groq(client, system, user)


def review_report(client: Groq, report: str) -> str:
    system = "You are a sharp academic peer reviewer. Be honest, specific, and constructive."
    user   = f"""Review the research report below strictly.

Report:
{report}

Respond in EXACTLY this format:

Score: X/10

Strengths:
- [strength 1]
- [strength 2]

Areas to Improve:
- [area 1]
- [area 2]

One-line Verdict:
[Your verdict]
"""
    return call_groq(client, system, user)


# ─── Extract score from critic output ─────────────────────────────────────────
def extract_score(feedback: str) -> str:
    for line in feedback.splitlines():
        if line.strip().lower().startswith("score:"):
            return line.split(":", 1)[-1].strip()
    return "N/A"


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔑 API Keys")
    st.caption("Leave blank to use your `.env` file")

    groq_input   = st.text_input("Groq API Key",   type="password", placeholder="gsk_...")
    tavily_input = st.text_input("Tavily API Key", type="password", placeholder="tvly-...")

    if groq_input:
        st.session_state["groq_key"]   = groq_input
    if tavily_input:
        st.session_state["tavily_key"] = tavily_input

    st.divider()
    st.markdown("### ⚙️ Settings")
    max_results = st.slider("Search results", 2, 6, 4)
    scrape_on   = st.toggle("Scrape top URL", value=True)

    st.divider()
    st.markdown("### 📦 Model")
    st.code(GROQ_MODEL, language=None)
    st.caption("Groq · Llama 3.3 · Free tier")

    st.divider()
    st.markdown("**Get free API keys:**")
    st.markdown("🟣 [Groq Console](https://console.groq.com)")
    st.markdown("🔵 [Tavily](https://app.tavily.com)")


# ─── Main Layout ──────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">AI Research Agent</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">// multi-agent · search → scrape → report → critique</div>', unsafe_allow_html=True)

col_input, col_btn = st.columns([5, 1])
with col_input:
    topic = st.text_input(
        label="topic",
        label_visibility="collapsed",
        placeholder="Enter a research topic  (e.g. 'Impact of AI on healthcare 2025')",
    )
with col_btn:
    run = st.button("Run →")

st.divider()

# ─── Run Pipeline ─────────────────────────────────────────────────────────────
if run:
    if not topic.strip():
        st.warning("Please enter a research topic.")
        st.stop()

    groq_client, tavily_client = get_clients()
    if groq_client is None:
        st.error("⚠️ API keys missing. Add them in the sidebar or your `.env` file.")
        st.stop()

    # ── Layout: progress column + results column ──────────────────────────────
    col_steps, col_results = st.columns([1, 2])

    with col_steps:
        st.markdown("#### Pipeline Steps")
        s1 = st.empty()
        s2 = st.empty()
        s3 = st.empty()
        s4 = st.empty()

        def step_card(slot, label, title, state="active"):
            """state: active | done | error"""
            icon = {"active": "⏳", "done": "✅", "error": "❌"}[state]
            slot.markdown(f"""
            <div class="step-card {state if state != 'active' else ''}">
                <div class="step-label">{label}</div>
                <div class="step-title">{icon} {title}</div>
            </div>""", unsafe_allow_html=True)

        step_card(s1, "STEP 01", "Web Search", "active")
        step_card(s2, "STEP 02", "Scraping",   "active")
        step_card(s3, "STEP 03", "Report",     "active")
        step_card(s4, "STEP 04", "Critique",   "active")

    with col_results:
        results_area = st.empty()
        results_area.info("Pipeline starting…")

    # ── Step 1: Search ────────────────────────────────────────────────────────
    step_card(s1, "STEP 01", "Searching the web…", "active")
    try:
        search_text, urls = search_web(tavily_client, topic)
        step_card(s1, "STEP 01", f"Web Search — {len(urls)} results", "done")
        with col_results:
            with st.expander("🔍 Search Results", expanded=False):
                st.markdown(search_text)
    except Exception as e:
        step_card(s1, "STEP 01", "Web Search failed", "error")
        st.error(f"Search error: {e}")
        st.stop()

    # ── Step 2: Scrape ────────────────────────────────────────────────────────
    scraped_text = ""
    if scrape_on and urls:
        step_card(s2, "STEP 02", "Scraping top URL…", "active")
        scraped_text = scrape_url(urls[0])
        if scraped_text:
            step_card(s2, "STEP 02", "Scraping — done", "done")
            with col_results:
                with st.expander("🌐 Scraped Content", expanded=False):
                    st.text(scraped_text[:800] + "…")
        else:
            step_card(s2, "STEP 02", "Scraping — skipped", "done")
    else:
        step_card(s2, "STEP 02", "Scraping — skipped", "done")

    # ── Step 3: Report ────────────────────────────────────────────────────────
    step_card(s3, "STEP 03", "Writing report…", "active")
    try:
        combined = search_text + "\n\n--- Scraped ---\n\n" + scraped_text
        report   = generate_report(groq_client, topic, combined)
        step_card(s3, "STEP 03", "Report — complete", "done")
    except Exception as e:
        step_card(s3, "STEP 03", "Report failed", "error")
        st.error(f"Report error: {e}")
        st.stop()

    # ── Step 4: Critique ──────────────────────────────────────────────────────
    step_card(s4, "STEP 04", "Running critique…", "active")
    try:
        feedback = review_report(groq_client, report)
        step_card(s4, "STEP 04", "Critique — complete", "done")
    except Exception as e:
        step_card(s4, "STEP 04", "Critique failed", "error")
        feedback = "Could not generate critique."

    results_area.empty()

    # ── Display results ───────────────────────────────────────────────────────
    with col_results:
        score = extract_score(feedback)

        # Metrics row
        m1, m2, m3 = st.columns(3)
        m1.metric("Sources Found", len(urls))
        m2.metric("Scraped", "Yes" if scraped_text else "No")
        m3.metric("Critic Score", score)

        st.markdown("#### 📄 Research Report")
        st.markdown(f'<div class="report-box">{report}</div>', unsafe_allow_html=True)

        st.markdown("#### 🧠 Critic Feedback")
        st.markdown(f'<div class="report-box">{feedback}</div>', unsafe_allow_html=True)

        # Download buttons
        st.divider()
        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "⬇️ Download Report",
                data=report,
                file_name=f"report_{topic[:30].replace(' ','_')}.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                "⬇️ Download Feedback",
                data=feedback,
                file_name=f"feedback_{topic[:30].replace(' ','_')}.txt",
                mime="text/plain",
                use_container_width=True,
            )

# ─── Empty state ──────────────────────────────────────────────────────────────
else:
    st.markdown("""
    <div style="text-align:center; padding: 4rem 0; color: #2a2a4a;">
        <div style="font-size:4rem; margin-bottom:1rem;">🔬</div>
        <div style="font-family:'JetBrains Mono',monospace; font-size:0.9rem; letter-spacing:0.1em;">
            ENTER A TOPIC ABOVE AND CLICK RUN
        </div>
    </div>
    """, unsafe_allow_html=True)
