from datetime import datetime, timezone
from app.agents.llm_client import get_llm_client
from typing import List, Dict, Any

# routing rules
def rule_based_route(query: str, has_pdf: bool) -> List[str]:
    q = query.lower()
    agents = []
    if has_pdf and ("summarize this" in q or "summarize" in q):
        agents.append("pdf_rag")
    if "recent papers" in q or "arxiv" in q or "paper" in q:
        agents.append("arxiv")
    if "latest news" in q or "recent developments" in q or "news" in q:
        agents.append("web_search")
    
    # fallback: if none chosen and pdf available -> pdf, otherwise web search
    if not agents:
        if has_pdf:
            agents.append("pdf_rag")
        else:
            agents.append("web_search")
    return agents

class Controller:
    def __init__(self):
        self.llm = get_llm_client()

    async def decide(self, query: str, has_pdf: bool, context: Dict[str, Any] = None) -> Dict[str, Any]:
        timestamp = datetime.now(timezone.utc).isoformat()
        # First: deterministic routing
        deterministic = rule_based_route(query, has_pdf)
        # Ask LLM for confirmation / more nuanced routing
        prompt = self._build_routing_prompt(query, has_pdf, deterministic, context or {})
        try:
            llm_res = self.llm.generate(prompt, max_tokens=256, thinking_budget=0)
            llm_text = llm_res["text"]
        except Exception as e:
            llm_text = f"LLM error: {e}"

        # Very simple extraction: look for agent names in LLM text
        chosen = deterministic[:]
        # if LLM suggests more agents, add them (naive parse)
        for a in ["pdf_rag", "web_search", "arxiv"]:
            if a in llm_text.lower() and a not in chosen:
                chosen.append(a)

        rationale = {
            "timestamp": timestamp,
            "query": query,
            "has_pdf": has_pdf,
            "deterministic_choice": deterministic,
            "llm_rationale": llm_text,
            "final_choice": chosen
        }
        return rationale

    def _build_routing_prompt(self, query: str, has_pdf: bool, deterministic: List[str], context: Dict[str, Any]) -> str:
        return f"""
            You are a routing controller. The user query is:
            """ + f"\"\"\"{query}\"\"\"" + f"""
            Has user uploaded a PDF? {has_pdf}
            Initial deterministic routing rules suggested: {deterministic}
            Context metadata: {context}
            Decide which agents should be invoked from: [pdf_rag, web_search, arxiv].
            Return a short JSON object with fields: agents (list), rationale (1-2 sentences).
            Only return the JSON object.
        """
