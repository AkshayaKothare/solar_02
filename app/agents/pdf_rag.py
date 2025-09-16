# agents/pdf_rag.py
import os
from typing import List, Dict, Any
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import json
from app.config import settings

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_FILE = os.path.join(settings.RAG_INDEX_DIR, "faiss.index")
METADATA_FILE = os.path.join(settings.RAG_INDEX_DIR, "metadata.json")

os.makedirs(settings.RAG_INDEX_DIR, exist_ok=True)

class PDFRAG:
    def __init__(self, embed_model_name: str = EMBED_MODEL_NAME):
        self.embedder = SentenceTransformer(embed_model_name)
        self.index = None
        self.metadata = []
        self._load_index()

    def _load_index(self):
        if os.path.exists(INDEX_FILE) and os.path.exists(METADATA_FILE):
            try:
                self.index = faiss.read_index(INDEX_FILE)
                with open(METADATA_FILE, "r", encoding="utf-8") as f:
                    self.metadata = json.load(f)
            except Exception as e:
                print("Failed to load RAG index:", e)
                self.index = None
                self.metadata = []
        else:
            self.index = None
            self.metadata = []

    def _save_index(self):
        if self.index is not None:
            faiss.write_index(self.index, INDEX_FILE)
            with open(METADATA_FILE, "w", encoding="utf-8") as f:
                json.dump(self.metadata, f, ensure_ascii=False, indent=2)

    def extract_text(self, pdf_path: str) -> str:
        doc = fitz.open(pdf_path)
        texts = []
        for page in doc:
            texts.append(page.get_text("text"))
        return "\n".join(texts)

    def chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        tokens = text.split()
        chunks = []
        i = 0
        while i < len(tokens):
            chunk = tokens[i:i+chunk_size]
            chunks.append(" ".join(chunk))
            i += chunk_size - overlap
        return chunks

    def ingest_pdf(self, pdf_path: str, doc_id: str = None):
        text = self.extract_text(pdf_path)
        chunks = self.chunk_text(text)
        embeddings = self.embedder.encode(chunks, convert_to_numpy=True)
        dim = embeddings.shape[1]
        if self.index is None:
            self.index = faiss.IndexFlatIP(dim)
        # Normalize for inner product similarity
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        for i, c in enumerate(chunks):
            self.metadata.append({
                "doc_id": doc_id or os.path.basename(pdf_path),
                "chunk": c[:1000]  # store truncated chunk for metadata
            })
        self._save_index()
        return len(chunks)

    def query(self, query: str, top_k: int = 5) -> List[Dict[str,Any]]:
        if self.index is None:
            return []
        q_emb = self.embedder.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(q_emb)
        D, I = self.index.search(q_emb, top_k)
        results = []
        for idx, score in zip(I[0], D[0]):
            if idx < len(self.metadata):
                results.append({
                    "score": float(score),
                    "metadata": self.metadata[idx]
                })
        return results

# singleton
pdf_rag = PDFRAG()
