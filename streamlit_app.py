# streamlit_app.py
import json
from pathlib import Path

import httpx
import streamlit as st

# ---------- Config ----------
DEFAULT_API = "http://127.0.0.1:8001"
DATA_DIR = Path("data_files")
DATA_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="Mt Hotham RAG UI", page_icon="⛷️", layout="wide")

# ---------- Sidebar ----------
st.sidebar.title(" Settings")
api_base = st.sidebar.text_input("API base URL", value=DEFAULT_API)

# Warmup control
if "did_warmup" not in st.session_state:
    st.session_state.did_warmup = False

colA, colB = st.sidebar.columns(2)
if colA.button("Check health"):
    try:
        r = httpx.get(f"{api_base}/health", timeout=20)
        r.raise_for_status()
        st.sidebar.success(r.json())
    except Exception as e:
        st.sidebar.error(f"Health failed: {e}")

if colB.button(" Warm up backend"):
    try:
        r = httpx.post(f"{api_base}/warmup", json={}, timeout=300)
        r.raise_for_status()
        st.session_state.did_warmup = True
        st.sidebar.success("Backend warmed ")
    except Exception as e:
        st.sidebar.error(f"Warmup failed: {e}")

st.sidebar.markdown("---")
st.sidebar.caption("Run API first:\n`uvicorn src.api:app --reload --port 8001`")

# ---------- Session state ----------
if "history" not in st.session_state:
    st.session_state.history = []  # list of dicts: {user, answer, meta}

# ---------- Tabs ----------
tab_chat, tab_ingest, tab_files, tab_debug = st.tabs(["💬 Chat", "📥 Ingest", "🗂️ Files", "🐛 Debug"])

# ---------- Chat Tab ----------
with tab_chat:
    st.header("💬 Chat with Mt Hotham Assistant")

    with st.form("chat_form", clear_on_submit=True):
        c1, c2 = st.columns([4, 1])
        with c1:
            message = st.text_input("Your question", placeholder="e.g., What are the winter visitation periods?")
        with c2:
            intent = st.text_input("Intent (optional)", value="")
        submitted = st.form_submit_button("Send")

    if submitted and message.strip():
        try:
            with st.spinner("Thinking..."):
                payload = {"message": message}
                if intent.strip():
                    payload["intent"] = intent.strip()
                r = httpx.post(f"{api_base}/chat", json=payload, timeout=180)
                r.raise_for_status()
                data = r.json()
                st.session_state.history.append({
                    "user": message,
                    "answer": data.get("answer", ""),
                    "meta": {k: v for k, v in data.items() if k not in ("answer",)}
                })
        except Exception as e:
            st.error(f"Chat call failed: {e}")

    # Render history (newest first)
    for turn in reversed(st.session_state.history):
        with st.chat_message("user"):
            st.write(turn["user"])
        with st.chat_message("assistant"):
            st.markdown(turn["answer"] or "_(no answer)_")
            if turn.get("meta"):
                with st.expander("Details"):
                    st.json(turn["meta"])

    cols = st.columns(2)
    if cols[0].button("🧹 Clear history"):
        st.session_state.history = []

# ---------- Ingest Tab ----------
with tab_ingest:
    st.header(" Build / Rebuild Vector DB")

    st.subheader("Upload files to data_files/")
    uploads = st.file_uploader(
        "Drop CSV / JSON / TXT / MD files",
        type=["csv", "json", "txt", "md"],
        accept_multiple_files=True
    )
    if uploads:
        saved = []
        for uf in uploads:
            dest = DATA_DIR / uf.name
            dest.write_bytes(uf.read())
            saved.append(str(dest))
        st.success(f"Saved: {saved}")

    st.markdown("---")
    st.subheader("Run ingest")
    c1, c2 = st.columns([1, 1])
    with c1:
        include_crawl = st.checkbox("Include crawl", value=False)
    with c2:
        crawl_depth = st.number_input("Crawl depth", min_value=0, max_value=4, value=1, step=1)

    if st.button(" Start ingest"):
        try:
            with st.spinner("Ingesting..."):
                payload = {"include_crawl": include_crawl, "crawl_depth": int(crawl_depth)}
                r = httpx.post(f"{api_base}/ingest", json=payload, timeout=600)
                r.raise_for_status()
                st.success("Ingest complete ")
                st.json(r.json())
        except Exception as e:
            st.error(f"Ingest failed: {e}")

# ---------- Files Tab ----------
with tab_files:
    st.header(" Default scanned files")
    try:
        r = httpx.get(f"{api_base}/ingest/default-files", timeout=20)
        r.raise_for_status()
        data = r.json()
        files = data.get("scanned_files", [])
        if files:
            st.write(f"Found **{len(files)}** files:")
            st.code("\n".join(files), language="text")
        else:
            st.info("No files found. Upload some in the Ingest tab.")
    except Exception as e:
        st.error(f"Unable to list files: {e}")

# ---------- Debug Tab ----------
with tab_debug:
    st.header(" Raw endpoint testers")

    colA, colB = st.columns(2)
    with colA:
        st.subheader("POST /chat (raw)")
        raw_chat = st.text_area("JSON payload", value=json.dumps({"message": "Hello"}, indent=2), height=160)
        if st.button("Send raw /chat"):
            try:
                r = httpx.post(f"{api_base}/chat", data=raw_chat, headers={"Content-Type": "application/json"}, timeout=180)
                st.json(r.json())
            except Exception as e:
                st.error(f"POST /chat failed: {e}")

    with colB:
        st.subheader("POST /ingest (raw)")
        raw_ingest = st.text_area("JSON payload", value=json.dumps({"include_crawl": False, "crawl_depth": 1}, indent=2), height=160)
        if st.button("Send raw /ingest"):
            try:
                r = httpx.post(f"{api_base}/ingest", data=raw_ingest, headers={"Content-Type": "application/json"}, timeout=600)
                st.json(r.json())
            except Exception as e:
                st.error(f"POST /ingest failed: {e}")

    st.markdown("---")
    st.subheader("POST /warmup (raw)")
    if st.button("Call /warmup"):
        try:
            r = httpx.post(f"{api_base}/warmup", json={}, timeout=300)
            r.raise_for_status()
            st.success("Warmup OK")
            st.json(r.json())
        except Exception as e:
            st.error(f"/warmup failed: {e}")
