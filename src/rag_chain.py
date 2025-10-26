# src/rag_chain.py
from __future__ import annotations

from typing import Dict, Any, Optional, List
from datetime import datetime
from zoneinfo import ZoneInfo
from functools import lru_cache
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# --- Prefer split packages; fallback to community if unavailable ---
try:
    from langchain_huggingface import (
        HuggingFaceEmbeddings,
        HuggingFacePipeline,
    )  # pre-1.0 or 1.x
except Exception:
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.llms import HuggingFacePipeline

try:
    from langchain_chroma import Chroma  # split package (preferred)
except Exception:
    from langchain_community.vectorstores import Chroma  # fallback

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain.docstore.document import Document

from src.config import settings
from src.prompts import SYSTEM_PRIMER, ANSWER_PROMPT
from src.router import route_intent

# --- Silence Chroma telemetry (no .env needed) ---
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")
os.environ.setdefault("CHROMA_TELEMETRY_ENABLED", "false")


# ---------------------------------------------------------
# Singletons — heavy objects are created once and cached
# ---------------------------------------------------------
@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=settings.embedding_model_name)


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    return Chroma(
        persist_directory=settings.chroma_dir,
        embedding_function=get_embeddings(),
        collection_name="mthotham",
    )


@lru_cache(maxsize=1)
def get_retriever():
    return get_vectorstore().as_retriever(search_kwargs={"k": 4})


@lru_cache(maxsize=1)
def get_llm() -> HuggingFacePipeline:
    """Cached TinyLlama (or your configured) model via HF pipeline."""
    # Use CPU unless CUDA is available
    device = 0 if torch.cuda.is_available() else -1
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    print(f"🔹 Loading model: {settings.llm_model_name} on device: {'cuda' if device == 0 else 'cpu'}")

    tok = AutoTokenizer.from_pretrained(settings.llm_model_name, use_fast=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        settings.llm_model_name,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    mdl.eval()

    gen = pipeline(
        task="text-generation",
        model=mdl,
        tokenizer=tok,
        max_new_tokens=256,          # keep answers snappy; raise if needed
        do_sample=False,             # deterministic decoding
        pad_token_id=tok.eos_token_id,
        device=device,
        return_full_text=False,      # 👈 RETURN ONLY THE NEW TEXT (no prompt echo)
    )

    return HuggingFacePipeline(pipeline=gen)

# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------
def _summarize_sources(docs: List[Document]) -> List[Dict[str, Any]]:
    return [
        {"snippet": (d.page_content or "")[:400], "metadata": getattr(d, "metadata", {})}
        for d in docs
    ]


# ---------------------------------------------------------
# Main RAG answer pipeline
# ---------------------------------------------------------
def answer(question: str, intent: Optional[str] = None) -> Dict[str, Any]:
    """
    1) retrieve top docs
    2) build prompt from templates
    3) generate grounded answer
    """
    final_intent = intent or route_intent(question)

    retriever = get_retriever()
    llm = get_llm()

    # New API: invoke() instead of get_relevant_documents()
    docs = retriever.invoke(question)

    prompt = PromptTemplate(
        template=ANSWER_PROMPT,
        input_variables=["context", "question"],
        partial_variables={"system_primer": SYSTEM_PRIMER},
    )

    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    output = (chain.invoke(question) or "").strip()

    return {
        "ok": True,
        "question": question,
        "intent": final_intent,
        "answer": output,
        "model": settings.llm_model_name,
        "time": datetime.now(ZoneInfo(settings.app_timezone)).isoformat(),
        "sources": _summarize_sources(docs),
    }
