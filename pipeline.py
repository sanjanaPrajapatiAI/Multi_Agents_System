"""
pipeline.py — Main Research Pipeline
=====================================
Uses: Groq (free LLM) + Tavily (search) + BeautifulSoup (scraping)

WHY GROQ?
- Free tier: ~14,400 requests/day (very generous)
- Extremely fast (runs Llama 3, Mixtral on their hardware)
- No local GPU needed, no install beyond `pip install groq`
- More stable than Gemini free tier for repeated calls

Sign up free at: https://console.groq.com
"""

import os
import time
import requests
from bs4 import BeautifulSoup
from groq import Groq
from tavily import TavilyClient
from dotenv import load_dotenv

# ─── Load environment variables from .env ────────────────────────────────────
load_dotenv()

# ─── Client setup ─────────────────────────────────────────────────────────────
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
tavily      = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

# Best free Groq model — fast, smart, 128k context
GROQ_MODEL = "llama-3.3-70b-versatile"   # ✅ Updated — llama3-70b-8192 was deprecated May 2025


# ─── Helper: call Groq with retry on rate-limit ───────────────────────────────
def call_groq(system_prompt: str, user_prompt: str, retries: int = 3) -> str:
    """
    Calls Groq API with a system + user message.
    Retries up to `retries` times if rate-limited (429).
    """
    for attempt in range(retries):
        try:
            response = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ],
                temperature=0.4,
                max_tokens=2048,
            )
            return response.choices[0].message.content

        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "rate" in error_str.lower():
                wait = 2 ** attempt  # exponential backoff: 1s, 2s, 4s
                print(f"  ⚠️  Rate limited. Waiting {wait}s before retry {attempt+1}/{retries}...")
                time.sleep(wait)
            else:
                # Non-rate-limit error — fail immediately with clear message
                raise RuntimeError(f"Groq API error: {error_str}") from e

    raise RuntimeError("Groq API failed after max retries. Check your GROQ_API_KEY or quota.")


# ─── Step 1: Web Search via Tavily ────────────────────────────────────────────
def search_web(topic: str) -> tuple[str, list[str]]:
    """
    Searches the web using Tavily.
    Returns: (formatted_text, list_of_urls)
    """
    print(f"\n🔍 Searching: '{topic}'")

    results = tavily.search(query=topic, max_results=4)

    urls = []
    formatted_chunks = []

    for r in results.get("results", []):
        url     = r.get("url", "")
        title   = r.get("title", "No title")
        content = r.get("content", "")[:500]  # cap per result

        if url:
            urls.append(url)

        formatted_chunks.append(f"### {title}\nURL: {url}\n{content}")

    formatted_text = "\n\n---\n\n".join(formatted_chunks)
    print(f"  ✅ Found {len(urls)} results.")
    return formatted_text, urls


# ─── Step 2: Scrape a URL ─────────────────────────────────────────────────────
def scrape_url(url: str, char_limit: int = 2000) -> str:
    """
    Scrapes clean text from a URL.
    Strips scripts, styles, nav, footer before extracting text.
    Returns empty string on failure (pipeline continues gracefully).
    """
    if not url or not url.startswith("http"):
        return ""

    try:
        headers  = {"User-Agent": "Mozilla/5.0 (compatible; ResearchBot/1.0)"}
        response = requests.get(url, timeout=8, headers=headers)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # Remove noise tags
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        text = soup.get_text(separator=" ", strip=True)
        return text[:char_limit]

    except requests.exceptions.Timeout:
        print(f"  ⚠️  Timeout scraping: {url}")
        return ""
    except requests.exceptions.HTTPError as e:
        print(f"  ⚠️  HTTP error scraping {url}: {e}")
        return ""
    except Exception as e:
        print(f"  ⚠️  Could not scrape {url}: {e}")
        return ""


# ─── Step 3: Generate Research Report ─────────────────────────────────────────
def generate_report(topic: str, research: str) -> str:
    """
    Uses Groq/Llama3 to write a structured research report.
    """
    print("\n✍️  Generating report...")

    system = (
        "You are an expert research analyst. "
        "Write clear, accurate, well-structured reports based only on provided research. "
        "Do not hallucinate facts not present in the research."
    )

    user = f"""Write a detailed research report on the topic below.

Topic: {topic}

Research Data:
{research}

Format your report exactly as:

## Introduction
[2-3 sentences introducing the topic]

## Key Findings
### Finding 1: [Title]
[Detailed explanation]

### Finding 2: [Title]
[Detailed explanation]

### Finding 3: [Title]
[Detailed explanation]

## Conclusion
[2-3 sentences summarizing insights]

## Sources
[List all URLs from the research]
"""

    return call_groq(system, user)


# ─── Step 4: Critic Review ────────────────────────────────────────────────────
def review_report(report: str) -> str:
    """
    Uses Groq/Llama3 to critically review the generated report.
    """
    print("\n🧠 Running critic review...")

    system = (
        "You are a sharp academic peer reviewer. "
        "Be honest, specific, and constructive."
    )

    user = f"""Review the research report below strictly.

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
[Your verdict here]
"""

    return call_groq(system, user)


# ─── Main Pipeline ─────────────────────────────────────────────────────────────
def run_research_pipeline(topic: str) -> dict:
    """
    Full pipeline:
      1. Search  → Tavily
      2. Scrape  → BeautifulSoup (first URL)
      3. Report  → Groq / Llama3
      4. Critique → Groq / Llama3
    """
    separator = "=" * 55

    # ── Step 1: Search ──────────────────────────────────────────
    print(f"\n{separator}")
    print("  STEP 1: Web Search")
    print(separator)
    search_text, urls = search_web(topic)
    print(search_text[:600] + "...\n")  # preview

    # ── Step 2: Scrape first URL ─────────────────────────────────
    print(f"{separator}")
    print("  STEP 2: Scraping Top Result")
    print(separator)
    scraped_text = ""
    if urls:
        print(f"  Scraping: {urls[0]}")
        scraped_text = scrape_url(urls[0])
        print(scraped_text[:400] + "...\n" if scraped_text else "  (Nothing scraped)\n")

    # ── Step 3: Generate Report ──────────────────────────────────
    print(f"{separator}")
    print("  STEP 3: Writing Report")
    print(separator)
    combined_research = search_text + "\n\n--- Scraped Content ---\n\n" + scraped_text
    report = generate_report(topic, combined_research)
    print(report)

    # ── Step 4: Critic Review ────────────────────────────────────
    print(f"\n{separator}")
    print("  STEP 4: Critic Review")
    print(separator)
    feedback = review_report(report)
    print(feedback)

    print(f"\n{separator}")
    print("  ✅ Pipeline Complete!")
    print(separator)

    return {"topic": topic, "report": report, "feedback": feedback}


# ─── Entry Point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    topic = input("\nEnter research topic: ").strip()
    if not topic:
        print("❌ No topic entered. Exiting.")
    else:
        result = run_research_pipeline(topic)
