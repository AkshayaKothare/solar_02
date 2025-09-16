# agents/web_search.py
import os
import requests
from app.config import settings
from typing import List, Dict

SERPAPI_URL = "https://serpapi.com/search"

def serpapi_search(query: str, api_key: str, num: int = 5) -> List[Dict]:
    params = {"q": query, "api_key": api_key, "num": num}
    resp = requests.get(SERPAPI_URL, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    results = []
    for r in data.get("organic_results", [])[:num]:
        results.append({
            "title": r.get("title"),
            "snippet": r.get("snippet") or r.get("snippet_html"),
            "link": r.get("link")
        })
    return results

def duckduckgo_search(query: str, num: int = 5) -> List[Dict]:
    # lightweight fallback using DuckDuckGo HTML results (no API key)
    url = "https://duckduckgo.com/html/"
    resp = requests.post(url, data={"q": query}, timeout=10)
    results = []
    # rudimentary parsing:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(resp.text, "html.parser")
    for a in soup.select(".result__a")[:num]:
        title = a.get_text()
        link = a.get("href")
        snippet_tag = a.find_parent().select_one(".result__snippet")
        snippet = snippet_tag.get_text() if snippet_tag else ""
        results.append({"title": title, "snippet": snippet, "link": link})
    return results

def web_search_agent(query: str, num: int = 5) -> Dict:
    api_key = settings.SERPAPI_KEY
    try:
        if api_key:
            res = serpapi_search(query, api_key, num=num)
        else:
            res = duckduckgo_search(query, num=num)
    except Exception as e:
        res = {"error": str(e), "results": []}
    return {"results": res}
