# agents/arxiv_agent.py
import requests
from typing import List, Dict
import xml.etree.ElementTree as ET

ARXIV_BASE = "http://export.arxiv.org/api/query"

def query_arxiv(search_query: str, max_results: int = 5) -> List[Dict]:
    params = {
        "search_query": search_query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "lastUpdatedDate",
        "sortOrder": "descending"
    }
    resp = requests.get(ARXIV_BASE, params=params, timeout=10)
    if resp.status_code != 200:
        return []
    root = ET.fromstring(resp.text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    entries = []
    for entry in root.findall("atom:entry", ns):
        title = entry.find("atom:title", ns).text.strip()
        summary = entry.find("atom:summary", ns).text.strip()
        link = entry.find("atom:id", ns).text.strip()
        authors = [a.find("atom:name", ns).text for a in entry.findall("atom:author", ns)]
        entries.append({"title": title, "summary": summary, "link": link, "authors": authors})
    return entries
