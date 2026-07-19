"""
agents.py — Agent Wrappers
============================
MAJOR CHANGES from original:
  - REMOVED: langchain `create_agent` — this function doesn't exist in
    current LangChain versions. The correct function is `create_react_agent`
    and it requires a completely different setup.
  - REMOVED: langchain-google-genai (caused 404 + compatibility errors)
  - ADDED: Simple agent classes that wrap Groq + your tools directly.
    This is cleaner, more debuggable, and doesn't depend on LangChain internals.

These agents can be used standalone or chained together in pipeline.py.
"""

import os
from groq import Groq
from dotenv import load_dotenv
from tools import web_search, scrape_url

load_dotenv()

# ─── Shared Groq client ───────────────────────────────────────────────────────
_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL   = "llama-3.3-70b-versatile"   # ✅ Updated — llama3-70b-8192 was deprecated May 2025


def _chat(system: str, user: str) -> str:
    """Internal helper: single Groq call."""
    resp = _client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        temperature=0.3,
        max_tokens=2048,
    )
    return resp.choices[0].message.content


# ─── Agent 1: Search Agent ────────────────────────────────────────────────────
class SearchAgent:
    """
    Searches the web and uses the LLM to summarize findings.
    Tool: web_search (Tavily)
    """

    def run(self, topic: str) -> str:
        """
        Search for a topic and return an LLM-summarized overview.
        """
        # 1. Call tool
        raw_results = web_search(topic, max_results=5)

        # 2. Format results for LLM
        chunks = []
        for r in raw_results["results"]:
            chunks.append(f"- {r['title']}\n  URL: {r['url']}\n  {r['content']}")
        formatted = "\n\n".join(chunks)

        # 3. Ask LLM to synthesize
        system = "You are a research assistant. Summarize web search results clearly and concisely."
        user   = f"Topic: {topic}\n\nSearch Results:\n{formatted}\n\nSummarize the key points found."

        return _chat(system, user)


# ─── Agent 2: Reader Agent ────────────────────────────────────────────────────
class ReaderAgent:
    """
    Scrapes a URL and uses the LLM to extract key information.
    Tool: scrape_url (BeautifulSoup)
    """

    def run(self, url: str, focus: str = "main ideas") -> str:
        """
        Scrape a URL and extract focused information using the LLM.

        Args:
            url: URL to scrape
            focus: What to focus on (e.g. "main ideas", "statistics", "dates")
        """
        # 1. Scrape
        raw_text = scrape_url(url)

        if raw_text.startswith("Error"):
            return f"Could not read page: {raw_text}"

        # 2. Ask LLM to extract
        system = "You are a careful reader. Extract and summarize only what's relevant."
        user   = f"From the page content below, extract: {focus}\n\nContent:\n{raw_text}"

        return _chat(system, user)


# ─── Chain 1: Writer Chain ────────────────────────────────────────────────────
def writer_chain(topic: str, research: str) -> str:
    """
    Takes a topic + raw research text → returns a formatted report.
    Equivalent to the original `writer_chain` but without LangChain overhead.
    """
    system = "You are an expert research writer. Write clear, structured, insightful reports."
    user   = f"""Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional."""

    return _chat(system, user)


# ─── Chain 2: Critic Chain ────────────────────────────────────────────────────
def critic_chain(report: str) -> str:
    """
    Reviews a research report and gives structured feedback.
    Equivalent to the original `critic_chain`.
    """
    system = "You are a sharp and constructive research critic. Be honest and specific."
    user   = f"""Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""

    return _chat(system, user)


# ─── Quick demo ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    topic = "Impact of AI on software engineering jobs"

    print("🔍 Running Search Agent...")
    search_summary = SearchAgent().run(topic)
    print(search_summary)

    print("\n✍️  Running Writer Chain...")
    report = writer_chain(topic, search_summary)
    print(report)

    print("\n🧠 Running Critic Chain...")
    feedback = critic_chain(report)
    print(feedback)
