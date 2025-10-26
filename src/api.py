# src/api.py
import os
from datetime import datetime
from zoneinfo import ZoneInfo
from typing import List, Optional, Any, Dict

# --- Disable telemetry early (no .env required) ---
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")
os.environ.setdefault("CHROMA_TELEMETRY_ENABLED", "false")

from fastapi import FastAPI, Query
from fastapi.responses import ORJSONResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

from src.ingest import run_ingest
from src.rag_chain import answer, get_embeddings, get_vectorstore, get_retriever, get_llm
from src.data_paths import list_data_files
from src.config import settings


app = FastAPI(
    title=f"Mt Hotham Assistant API ({settings.llm_model_name})",
    description=(
        "Local RAG pipeline using TinyLlama and Chroma vectorstore. "
        "Supports ingestion of local CSV/JSON/TXT/MD files plus optional site crawl."
    ),
    version="2.1.1",
    default_response_class=ORJSONResponse,
)


# ---------------- Models ----------------
class ChatRequest(BaseModel):
    message: str = Field(..., description="User query")
    intent: Optional[str] = Field(None, description="Optional intent override")


class IngestRequest(BaseModel):
    include_crawl: bool = Field(False, description="Also crawl official pages")
    crawl_depth: int = Field(1, description="Crawl depth for site crawling")
    extra_paths: Optional[List[str]] = Field(None, description="Extra files to ingest")


# ---------------- Helpers ----------------
def _extract_final_answer(res: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {"ok": True, "answer": ""}

    if isinstance(res, dict):
        for key in ("answer", "result", "output", "text"):
            if key in res and isinstance(res[key], (str, bytes)):
                out["answer"] = res[key].decode() if isinstance(res[key], bytes) else res[key]
                break
        else:
            out["answer"] = str(res)

        meta = {}
        for k in ("question", "intent", "context_used", "chunks", "latency_ms", "sources"):
            if k in res:
                meta[k] = res[k]
        out["meta"] = meta or None

    elif isinstance(res, (str, bytes)):
        out["answer"] = res.decode() if isinstance(res, bytes) else res
    else:
        out["answer"] = str(res)

    return out


def _stamp(payload: Dict[str, Any]) -> Dict[str, Any]:
    payload["served_by"] = settings.llm_model_name
    payload["timestamp"] = datetime.now(ZoneInfo(settings.app_timezone)).isoformat()
    return payload


# -------------- Startup Warmup --------------
@app.on_event("startup")
def _startup_warm():
    try:
        _ = get_embeddings()
        _ = get_vectorstore()
        rtr = get_retriever()
        _ = rtr.invoke("warmup: hello mt hotham")   # <- new API
        llm = get_llm()
        if hasattr(llm, "invoke"):
            llm.invoke("Warmup OK")
    except Exception:
        pass


# -------------- Health --------------
@app.get("/health")
def health():
    return {
        "ok": True,
        "service": "mthotham-assistant",
        "model": settings.llm_model_name,
        "embedding_model": settings.embedding_model_name,
        "time": datetime.now(ZoneInfo(settings.app_timezone)).isoformat(),
    }


# -------------- Manual Warmup --------------
@app.post("/warmup")
def warmup_endpoint():
    _ = get_embeddings()
    _ = get_vectorstore()
    rtr = get_retriever()
    llm = get_llm()

    try:
        _ = rtr.invoke("warmup: hello mt hotham")  # <- new API
    except Exception:
        pass
    try:
        if hasattr(llm, "invoke"):
            _ = llm.invoke("Warmup OK")
    except Exception:
        pass

    return _stamp({"ok": True, "warmed": ["embeddings", "vectorstore", "retriever", "llm"]})


# -------------- Ingest --------------
@app.post("/ingest")
def ingest_endpoint(req: IngestRequest):
    print(f"📥 Ingest request: crawl={req.include_crawl}, depth={req.crawl_depth}")
    res = run_ingest(
        include_crawl=req.include_crawl,
        crawl_depth=req.crawl_depth,
        extra_paths=req.extra_paths,
    )
    return res


@app.get("/ingest/default-files")
def list_default_files():
    return {"scanned_files": list_data_files()}


# -------------- Chat --------------
@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    # Optional warmup via chat
    if (req.intent and req.intent.lower() == "warmup") or req.message.strip() == "__warmup__":
        _ = get_embeddings(); _ = get_vectorstore(); _ = get_retriever(); _ = get_llm()
        return {"answer": "warmed"}

    print(f"💬 Chat request: {req.message[:80]}...")
    raw = answer(req.message, intent=req.intent)

    # Return ONLY the final text (keep a simple JSON with "answer")
    if isinstance(raw, dict) and "answer" in raw:
        return {"answer": raw["answer"]}
    return {"answer": str(raw)}


# -------------- Simple GET --------------
@app.get("/GetData")
def get_data(
    q: str = Query(..., description="Your search query"),
    intent: Optional[str] = Query(None, description="Optional intent override"),
):
    print(f"🔎 GET request: {q[:80]}...")
    raw = answer(q, intent=intent)
    clean = _extract_final_answer(raw)
    return _stamp(clean)
