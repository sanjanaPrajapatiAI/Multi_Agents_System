"""
tools.py — Reusable Tool Functions
====================================
These are standalone functions (NOT broken LangChain agents).
Can be imported into any pipeline or used independently.

CHANGE: Removed @tool decorator from langchain — it caused import
        errors with newer LangChain versions and isn't needed here.
        These are plain Python functions, which are simpler and more
        compatible across environments.
"""

import os
import json
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
from dotenv import load_dotenv

load_dotenv()

# ─── Setup ────────────────────────────────────────────────────────────────────
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


# ─── Tool 1: Web Search ───────────────────────────────────────────────────────
def web_search(query: str, max_results: int = 5) -> dict:
    """
    Search the web using Tavily and return structured results.

    Args:
        query: Search query string
        max_results: Number of results to fetch (default 5)

    Returns:
        dict with 'query', 'results' (list of dicts with url/title/content/score)
    """
    raw = tavily.search(query=query, max_results=max_results)

    formatted_results = []
    for r in raw.get("results", []):
        formatted_results.append({
            "url":     r.get("url", ""),
            "title":   r.get("title", ""),
            "content": r.get("content", "")[:300],   # cap at 300 chars per result
            "score":   r.get("score", 0.0),
        })

    return {
        "query":   query,
        "results": formatted_results,
    }


# ─── Tool 2: URL Scraper ──────────────────────────────────────────────────────
def scrape_url(url: str, char_limit: int = 3000) -> str:
    """
    Scrape clean readable text from a URL.

    Args:
        url: Full URL to scrape (must start with http/https)
        char_limit: Max characters to return (default 3000)

    Returns:
        Cleaned text string, or error message on failure
    """
    if not url or not url.startswith("http"):
        return "Invalid URL: must start with http:// or https://"

    try:
        headers  = {"User-Agent": "Mozilla/5.0 (compatible; ResearchBot/1.0)"}
        response = requests.get(url, timeout=8, headers=headers)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # Strip non-content tags
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        text = soup.get_text(separator=" ", strip=True)
        return text[:char_limit]

    except requests.exceptions.Timeout:
        return f"Error: Request timed out for {url}"
    except requests.exceptions.HTTPError as e:
        return f"Error: HTTP {e.response.status_code} for {url}"
    except Exception as e:
        return f"Error scraping {url}: {str(e)}"


# ─── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🔍 Testing web_search...\n")
    results = web_search("latest AI agent frameworks 2025")
    print(json.dumps(results, indent=2))

    if results["results"]:
        first_url = results["results"][0]["url"]
        print(f"\n🌐 Testing scrape_url on: {first_url}\n")
        scraped = scrape_url(first_url)
        print(scraped[:500])
