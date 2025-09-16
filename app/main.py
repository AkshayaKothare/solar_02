import os
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from app.config import settings
from app.agents.controller import Controller
from app.agents.pdf_rag import pdf_rag
from app.agents.arxiv_agent import query_arxiv
from app.agents.web_search import web_search_agent
from app.agents.llm_client import get_llm_client
from app.logs.logger import append_log, read_logs
import uuid
import datetime

app = FastAPI(title="Multi-Agentic System")
app.mount("/static", StaticFiles(directory="app/static"), name="static")

controller = Controller()

# Simple index
@app.get("/", response_class=HTMLResponse)
async def index():
    with open("app/static/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/upload_pdf")
async def upload_pdf(file: UploadFile = File(...)):
    # Basic security: limit size and extension
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDFs allowed")
    size_bytes = 0
    tmp_path = os.path.join(settings.STORAGE_DIR, f"{uuid.uuid4()}.pdf")
    os.makedirs(settings.STORAGE_DIR, exist_ok=True)
    with open(tmp_path, "wb") as buffer:
        content = await file.read()
        size_bytes = len(content)
        if size_bytes > settings.MAX_PDF_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(status_code=400, detail="File too large")
        buffer.write(content)
    # ingest to RAG
    count = pdf_rag.ingest_pdf(tmp_path, doc_id=file.filename)
    return {"filename": file.filename, "chunks_indexed": count}

@app.post("/ask")
async def ask(query: str = Form(...), upload_present: bool = Form(False)):
    # Decide
    decision = await controller.decide(query=query, has_pdf=upload_present)
    agents_called = decision["final_choice"]
    trace = {
        "id": str(uuid.uuid4()),
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "query": query,
        "decision": decision,
        "agents_called": [],
    }

    answers = []

    # Call chosen agents
    if "pdf_rag" in agents_called:
        pdf_hits = pdf_rag.query(query, top_k=3)
        trace["agents_called"].append({"agent": "pdf_rag", "results": pdf_hits})
        # lightweight synthesis: pick top passages
        answers.append({"source": "pdf_rag", "passages": pdf_hits})

    if "web_search" in agents_called:
        web_res = web_search_agent(query)
        trace["agents_called"].append({"agent": "web_search", "results": web_res})
        answers.append({"source": "web_search", "results": web_res})

    if "arxiv" in agents_called:
        arxiv_res = query_arxiv(query, max_results=3)
        trace["agents_called"].append({"agent": "arxiv", "results": arxiv_res})
        answers.append({"source": "arxiv", "results": arxiv_res})

    # Synthesize final answer via LLM (controller uses LLM to synthesize)
    synthesis_prompt = build_synthesis_prompt(query, answers)
    try:
        llm = get_llm_client()
        synth = llm.generate(synthesis_prompt, max_tokens=600)
        final_answer = synth["text"]
    except Exception as e:
        final_answer = "Synthesis failed: " + str(e)

    trace["final_answer"] = final_answer
    append_log(trace)

    return JSONResponse({
        "answer": final_answer,
        "agents_used": agents_called,
        "controller_rationale": decision,
    })

@app.get("/logs")
async def get_logs():
    return read_logs()

def build_synthesis_prompt(query: str, answers: list) -> str:
    # Create a structured prompt describing retrieved docs
    parts = [f"User query: {query}\n"]
    for a in answers:
        parts.append(f"Source: {a['source']}\nData: {a.get('passages') or a.get('results')}\n")
    parts.append("Synthesize a concise, referenced answer. Include citations like [pdf_rag], [web_search], [arxiv] where applicable.")
    return "\n".join(parts)
