# Mt Hotham LangChain RAG Chatbot (Postman API Ready)

A local **RAG chatbot** for Mt Hotham content.  
It ingests your CSV/JSON/TXT/MD files from `data_files/`, stores them in a **Chroma** vector DB, and serves answers via **FastAPI**.

## ✨ Features
- Drag-and-drop files into `data_files/` (auto-scanned: `.csv`, `.json`, `.txt`, `.md`)
- Vector DB: Chroma (auto-created at `data/chroma/`)
- Endpoints:
  - `POST /ingest` — build/rebuild vector DB
  - `POST /chat` — ask a question (RAG + optional tools)
  - `GET /GetData` — quick GET for Postman
  - `GET /ingest/default-files` — list scanned files
  - `GET /health` — health check

## ✅ Requirements
- Python 3.9–3.12
- `OPENAI_API_KEY` in `.env`

## 🚀 Quickstart
```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt

# edit .env and set OPENAI_API_KEY=sk-...

# Put your files into ./data_files/  (csv/json/txt/md)

# Start API
uvicorn src.api:app --reload --port 8001


# Build the vector DB (ingest data_files/)
curl -X POST "http://127.0.0.1:8001/ingest" \
  -H "Content-Type: application/json" \
  -d '{"include_crawl": false}'


curl -X POST http://127.0.0.1:8000/chat \
     -H "Content-Type: application/json" \
     -d '{"query": cl}'




     

⸻
Winter & Visitation

What is the winter visitation period?

Who collects visitation data?

What years are covered in the visitation data?

Where is the 2024 visitation report?

What is shown in the 2024 report?

How many alpine resorts are listed by ARV?

🌞 Summer & Seasonal Context

When does the summer season start?

When does the summer season end?

What months are in the snow season?

🏔 Mt Hotham & ARV Info

What is ARV?

Who manages Mt Hotham resort?

Where is the historical visitation data stored?

Which site provides snow depth data?

📊 Events & Trends

Does the data mention COVID-19 restrictions?

What does the 58% increase mean?

How did visitation change after 2020?

💬 General / Fallback

What is the weather like at Mt Hotham?

Who is the CEO of Alpine Resorts Victoria?

Tell me about the Mt Hotham snow season.

When were all lifts open last season?